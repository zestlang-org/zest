//! Standalone unit tests for the external accelerator seam (`src/zest_ssa/accel_seam.zig`).
//!
//! Covers:
//! 1. Canonical `ZACC` v1 request & `ZACR` v1 response wire round-trips (including
//!    complex GPU IR with blocks, block params, constants, shared slots, `-fzest`
//!    parameter metadata, call stack metadata, symbol tables `uavs`/`lazy_syms`/
//!    `extern_syms`, and `verify.verify` soundness).
//! 2. Exhaustive malformed-envelope rejection (bad magic, unsupported version,
//!    non-zero reserved bytes/flags, invalid enums, invalid `MemFlags` addr_space
//!    bits 5..7 & `_pad`, truncated headers/payloads, trailing garbage, oversized
//!    length headers, OOB `br_if`/`br_table`/`ExtraRange`/`SlotId`/`BlockId`/
//!    `sym_id`/operand `InstId`) with zero allocator leaks.
//! 3. `FailingAllocator` OOM sweep over request & response encode/decode.
//! 4. Open-Core stub behavior (`resolveBinary` == null, `compileKernel` ->
//!    `error.AccelPluginNotInstalled` + canonical `NOT_INSTALLED_MSG`).
//! 5. End-to-end subprocess pipe framing (`compileKernelWithBinary`) against
//!    hermetic mock plugin scripts inside `testing.tmpDir` (zero `/tmp` usage):
//!    - Normal `.ok`, `.license_required`, non-zero crash, and `.ok`+non-zero-exit
//!      stderr fallback diagnostics.
//!    - Large >128 KiB request with mock writing >128 KiB to stderr BEFORE reading
//!      stdin (proves concurrent stdin streaming prevents deadlock).
//!    - Mock writing >`MAX_STDERR_BYTES` (300 KiB) to stderr while returning `.ok`
//!      (proves bounded stderr capture without deadlock or stdout truncation).
//!    - Mock exceeding `max_response_bytes` -> `error.ResponseTooLarge` with clean
//!      `MultiReader` teardown before child kill/reap.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const ir = @import("ir.zig");
const verify_mod = @import("verify.zig");
const seam = @import("accel_seam.zig");

const Func = ir.Func;
const MemFlags = ir.MemFlags;
const TargetConfig = ir.TargetConfig;

fn buildSampleGpuKernel(gpa: std.mem.Allocator) !Func {
    const gpu_t: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var f = Func.init("saxpy_mma_kernel", gpu_t);
    errdefer f.deinit(gpa);
    f.zest_verified = true;

    const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 256, .alignment = 16 });
    _ = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });

    const bb0 = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const lid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const x_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const y_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const alpha = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 16 });
    const n = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 20 });
    const sh_ptr = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });
    const c4 = try f.addIconst(gpa, bb0, .i64, 4);
    const f_zero = try f.addFconst(gpa, bb0, .f32, 0);
    const f_one = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
    const in_bounds = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid, .b = n } });
    _ = try f.addBrIf(gpa, bb0, in_bounds, bb_body, &.{ gid, f_zero }, bb_exit, &.{f_one});

    const p_idx = try f.addBlockParam(gpa, bb_body, .i32);
    const p_acc = try f.addBlockParam(gpa, bb_body, .f32);
    const idx64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = p_idx } });
    const byte_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = idx64, .b = c4 } });
    const x_elem_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_ptr, .b = byte_off } });
    const y_elem_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y_ptr, .b = byte_off } });

    var gflags = MemFlags.fromAlign(4);
    gflags.addr_space = .global;
    const xv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x_elem_ptr, .off = 0, .flags = gflags } });
    const yv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = y_elem_ptr, .off = 0, .flags = gflags } });
    const prod = try f.appendInst(gpa, bb_body, .fma, .f32, .{ .fma = .{ .a = alpha, .b = xv, .c = yv } });
    const reduced = try f.appendInst(gpa, bb_body, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = prod } });
    const out_v = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = reduced, .b = p_acc } });

    var sflags = MemFlags.fromAlign(4);
    sflags.addr_space = .shared;
    const lid64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = lid } });
    const sh_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = lid64, .b = c4 } });
    const sh_elem = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sh_ptr, .b = sh_off } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = sh_elem, .val = out_v, .off = 0, .flags = sflags } });
    _ = try f.appendInst(gpa, bb_body, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = y_elem_ptr, .val = out_v, .off = 0, .flags = gflags } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{out_v});

    _ = try f.addBlockParam(gpa, bb_exit, .f32);
    _ = try f.addRet(gpa, bb_exit, &.{});

    try verify_mod.verify(gpa, &f);
    return f;
}

/// Builds a verified function exercising ALL 9 `ir.Func` metadata & symbol-table fields:
/// `param_const_ro_mask`, `param_mut_noalias_mask`, `param_deref`, `param_slice_len`,
/// `call_stack_bytes`, `call_stack_align`, `uavs`, `lazy_syms`, and `extern_syms`.
fn buildMetadataRichFunc(gpa: std.mem.Allocator) !Func {
    var f = Func.init("meta_rich_fn", .{ .ptr_bits = 64, .endian = .little });
    errdefer f.deinit(gpa);
    f.abi_cc = .sysv;
    f.zest_verified = true;
    f.call_stack_bytes = 64;
    f.call_stack_align = 32;
    try f.addRetType(gpa, .i64);

    const uav0 = try f.addUav(gpa, 111, 222);
    const lazy0 = try f.addLazySym(gpa, 1, 333);
    const ext0 = try f.addExternSym(gpa, "__zest_helper_sym");

    const bb0 = try f.addBlock(gpa);
    const p_ro = try f.addBlockParam(gpa, bb0, .ptr);
    const p_ro_len = try f.addBlockParam(gpa, bb0, .i64);
    const p_mut = try f.addBlockParam(gpa, bb0, .ptr);
    _ = p_ro_len;

    f.param_const_ro_mask = 1 << 0;
    f.param_mut_noalias_mask = 1 << 2;
    f.param_deref[2] = .{ .bytes = 16, .align_log2 = 3 };
    f.param_slice_len[0] = 1;

    const u_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
    const l_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = lazy0 } });
    const v_ro = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_ro, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const v_u = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = u_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const v_l = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = l_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const sum0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v_ro, .b = v_u } });
    const sum1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sum0, .b = v_l } });
    const call_res = try f.addCall(gpa, bb0, .i64, .extern_sym, ext0, 0, &.{sum1});
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_mut, .val = call_res, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.addRet(gpa, bb0, &.{call_res});

    try verify_mod.verify(gpa, &f);
    return f;
}

test "accel_seam: ZACC v1 request round-trip preserves metadata and flat-SoA ZestSSA IR" {
    const gpa = testing.allocator;
    var f = try buildSampleGpuKernel(gpa);
    defer f.deinit(gpa);

    const req: seam.Request = .{
        .target_kind = .ptx,
        .flags = .{ .trace_waves = true, .fast_math = false, .debug_info = true },
        .entry_name = "main",
        .target_arch = "sm_89",
        .workgroup_size = .{ 128, 2, 1 },
        .push_const_size = 24,
        .func = &f,
    };

    const wire = try seam.encodeRequest(gpa, &req);
    defer gpa.free(wire);

    try testing.expectEqualStrings("ZACC", wire[0..4]);
    try testing.expectEqual(seam.ABI_VERSION, std.mem.readInt(u16, wire[4..6], .little));

    var dec = try seam.decodeRequest(gpa, wire);
    defer dec.deinit(gpa);

    try testing.expectEqual(seam.TargetKind.ptx, dec.target_kind);
    try testing.expect(dec.flags.trace_waves);
    try testing.expect(!dec.flags.fast_math);
    try testing.expect(dec.flags.debug_info);
    try testing.expectEqualStrings("main", dec.entry_name);
    try testing.expectEqualStrings("sm_89", dec.target_arch);
    try testing.expectEqual([3]u32{ 128, 2, 1 }, dec.workgroup_size);
    try testing.expectEqual(@as(u32, 24), dec.push_const_size);

    try testing.expectEqualStrings(f.name, dec.func.name);
    try testing.expectEqual(f.target.ptr_bits, dec.func.target.ptr_bits);
    try testing.expectEqual(f.target.endian, dec.func.target.endian);
    try testing.expectEqual(f.zest_verified, dec.func.zest_verified);
    try testing.expectEqual(f.slots.items.len, dec.func.slots.items.len);
    try testing.expectEqual(f.gpu_shared_slots.items.len, dec.func.gpu_shared_slots.items.len);
    try testing.expectEqual(f.blocks.items.len, dec.func.blocks.items.len);
    try testing.expectEqual(f.insts.items.len, dec.func.insts.items.len);
    try testing.expectEqualSlices(u32, f.extra.items, dec.func.extra.items);

    // Reconstructed IR must pass full ZestSSA structural + dominance verification!
    try verify_mod.verify(gpa, &dec.func);

    // Canonical determinism: re-encoding the decoded request produces byte-identical wire output.
    const re_req: seam.Request = .{
        .target_kind = dec.target_kind,
        .flags = dec.flags,
        .entry_name = dec.entry_name,
        .target_arch = dec.target_arch,
        .workgroup_size = dec.workgroup_size,
        .push_const_size = dec.push_const_size,
        .func = &dec.func,
    };
    const wire2 = try seam.encodeRequest(gpa, &re_req);
    defer gpa.free(wire2);
    try testing.expectEqualSlices(u8, wire, wire2);
}

test "accel_seam: ZACC v1 round-trips all 9 ir.Func metadata & symbol-table fields with OOM safety" {
    const gpa = testing.allocator;
    var f = try buildMetadataRichFunc(gpa);
    defer f.deinit(gpa);

    const req: seam.Request = .{
        .target_kind = .amdgcn,
        .entry_name = "meta_rich_fn",
        .target_arch = "gfx90c",
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 0,
        .func = &f,
    };

    const wire = try seam.encodeRequest(gpa, &req);
    defer gpa.free(wire);

    var dec = try seam.decodeRequest(gpa, wire);
    defer dec.deinit(gpa);

    try testing.expectEqual(f.param_const_ro_mask, dec.func.param_const_ro_mask);
    try testing.expectEqual(f.param_mut_noalias_mask, dec.func.param_mut_noalias_mask);
    try testing.expectEqual(f.param_deref, dec.func.param_deref);
    try testing.expectEqual(f.param_slice_len, dec.func.param_slice_len);
    try testing.expectEqual(f.call_stack_bytes, dec.func.call_stack_bytes);
    try testing.expectEqual(f.call_stack_align, dec.func.call_stack_align);

    try testing.expectEqual(@as(usize, 1), dec.func.uavs.items.len);
    try testing.expectEqual(f.uavs.items[0], dec.func.uavs.items[0]);
    try testing.expectEqual(@as(usize, 1), dec.func.lazy_syms.items.len);
    try testing.expectEqual(f.lazy_syms.items[0], dec.func.lazy_syms.items[0]);
    try testing.expectEqual(@as(usize, 1), dec.func.extern_syms.items.len);
    try testing.expectEqualStrings("__zest_helper_sym", dec.func.extern_syms.items[0]);

    try verify_mod.verify(gpa, &dec.func);

    // OOM sweep across decodeRequest (covering extern_syms allocations too!) with zero leaks.
    var fail_idx: usize = 0;
    while (fail_idx < 256) : (fail_idx += 1) {
        var fa = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (seam.decodeRequest(fa.allocator(), wire)) |d_val| {
            var d = d_val;
            d.deinit(fa.allocator());
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try testing.expect(fail_idx > 0 and fail_idx < 256);
}

test "accel_seam: ZACR v1 response round-trip across all Status values" {
    const gpa = testing.allocator;

    const cases = [_]seam.Response{
        .{ .status = .ok, .artifact_bytes = ".version 7.8\n.target sm_89\n", .diag_msg = "" },
        .{ .status = .unsupported, .artifact_bytes = "", .diag_msg = "unsupported op on target" },
        .{ .status = .invalid_ir, .artifact_bytes = "", .diag_msg = "divergent barrier in bb2" },
        .{ .status = .license_required, .artifact_bytes = "", .diag_msg = "valid zest-accel license required" },
        .{ .status = .internal_error, .artifact_bytes = "", .diag_msg = "register allocator failed" },
    };

    for (cases) |c| {
        const wire = try seam.encodeResponse(gpa, &c);
        defer gpa.free(wire);
        try testing.expectEqualStrings("ZACR", wire[0..4]);

        var dec = try seam.decodeResponse(gpa, wire);
        defer dec.deinit(gpa);
        try testing.expectEqual(c.status, dec.status);
        try testing.expectEqualSlices(u8, c.artifact_bytes, dec.artifact_bytes);
        try testing.expectEqualSlices(u8, c.diag_msg, dec.diag_msg);
    }
}

test "accel_seam: rejects malformed ZACC/ZACR envelopes with zero leaks" {
    const gpa = testing.allocator;
    var f = try buildSampleGpuKernel(gpa);
    defer f.deinit(gpa);

    const valid_req = try seam.encodeRequest(gpa, &.{
        .target_kind = .amdgcn,
        .entry_name = "kmain",
        .target_arch = "gfx90c",
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .func = &f,
    });
    defer gpa.free(valid_req);

    // 1. Bad magic
    {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        bad[0] = 'X';
        try testing.expectError(error.InvalidMagic, seam.decodeRequest(gpa, bad));
    }

    // 2. Unsupported version (0 and 2)
    for ([_]u16{ 0, 2, 0xffff }) |bad_ver| {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        std.mem.writeInt(u16, bad[4..6], bad_ver, .little);
        try testing.expectError(error.UnsupportedVersion, seam.decodeRequest(gpa, bad));
    }

    // 3. Invalid target_kind
    {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        bad[6] = 99;
        try testing.expectError(error.InvalidTargetKind, seam.decodeRequest(gpa, bad));
    }

    // 4. Non-zero reserved byte / reserved flag bits / header_pad
    {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        bad[7] = 1;
        try testing.expectError(error.InvalidHeader, seam.decodeRequest(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        std.mem.writeInt(u16, bad[8..10], 0x8000, .little);
        try testing.expectError(error.InvalidHeader, seam.decodeRequest(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        std.mem.writeInt(u16, bad[14..16], 1, .little);
        try testing.expectError(error.InvalidHeader, seam.decodeRequest(gpa, bad));
    }

    // 5. Oversized entry_name_len
    {
        const bad = try gpa.dupe(u8, valid_req);
        defer gpa.free(bad);
        std.mem.writeInt(u16, bad[10..12], seam.MAX_NAME_BYTES + 1, .little);
        try testing.expectError(error.PayloadTooLarge, seam.decodeRequest(gpa, bad));
    }

    // 6. Truncated request at header & mid-payload boundaries
    try testing.expectError(error.TruncatedPayload, seam.decodeRequest(gpa, valid_req[0..10]));
    try testing.expectError(error.TruncatedPayload, seam.decodeRequest(gpa, valid_req[0 .. valid_req.len - 1]));

    // 7. Trailing byte on request
    {
        var trailing = try gpa.alloc(u8, valid_req.len + 1);
        defer gpa.free(trailing);
        @memcpy(trailing[0..valid_req.len], valid_req);
        trailing[valid_req.len] = 0;
        try testing.expectError(error.TrailingBytes, seam.decodeRequest(gpa, trailing));
    }

    // 8. Response malformed checks: bad magic, bad version, bad status, reserved, oversized, truncated, trailing
    const valid_resp = try seam.encodeResponse(gpa, &.{
        .status = .ok,
        .artifact_bytes = "ELF_OR_PTX",
        .diag_msg = "ok",
    });
    defer gpa.free(valid_resp);

    {
        const bad = try gpa.dupe(u8, valid_resp);
        defer gpa.free(bad);
        bad[3] = 'X';
        try testing.expectError(error.InvalidMagic, seam.decodeResponse(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_resp);
        defer gpa.free(bad);
        std.mem.writeInt(u16, bad[4..6], 99, .little);
        try testing.expectError(error.UnsupportedVersion, seam.decodeResponse(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_resp);
        defer gpa.free(bad);
        bad[6] = 42;
        try testing.expectError(error.InvalidStatus, seam.decodeResponse(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_resp);
        defer gpa.free(bad);
        bad[7] = 1;
        try testing.expectError(error.InvalidHeader, seam.decodeResponse(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_resp);
        defer gpa.free(bad);
        std.mem.writeInt(u32, bad[8..12], seam.MAX_RESPONSE_BYTES + 1, .little);
        try testing.expectError(error.PayloadTooLarge, seam.decodeResponse(gpa, bad));
    }
    {
        const bad = try gpa.dupe(u8, valid_resp);
        defer gpa.free(bad);
        std.mem.writeInt(u32, bad[12..16], seam.MAX_DIAG_BYTES + 1, .little);
        try testing.expectError(error.PayloadTooLarge, seam.decodeResponse(gpa, bad));
    }
    try testing.expectError(error.TruncatedPayload, seam.decodeResponse(gpa, valid_resp[0..8]));
    try testing.expectError(error.TruncatedPayload, seam.decodeResponse(gpa, valid_resp[0 .. valid_resp.len - 1]));
    {
        var trailing = try gpa.alloc(u8, valid_resp.len + 1);
        defer gpa.free(trailing);
        @memcpy(trailing[0..valid_resp.len], valid_resp);
        trailing[valid_resp.len] = 0xff;
        try testing.expectError(error.TrailingBytes, seam.decodeResponse(gpa, trailing));
    }
}

test "accel_seam: decodeMemFlags rejects invalid AddrSpace (5..7) and non-zero _pad without UB" {
    const gpa = testing.allocator;

    // Build a tiny function whose final instruction before `ret` is a `.load` so we
    // can patch its 2-byte `MemFlags` wire field directly to test untrusted wire bits.
    var f = Func.init("memflags_test", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{
        .ptr = ptr,
        .off = 0,
        .flags = MemFlags.fromAlign(4),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    const wire = try seam.encodeRequest(gpa, &.{
        .target_kind = .ptx,
        .entry_name = "main",
        .func = &f,
    });
    defer gpa.free(wire);

    // Payload tail layout: `.load` payload (ptr: u32, off: i32, flags: u16) followed by
    // `.ret` payload (start: u32, len: u32 = 8 bytes). So `flags` lives at `wire.len - 10 .. wire.len - 8`.
    const flags_off = wire.len - 10;
    const orig_flags = std.mem.readInt(u16, wire[flags_off..][0..2], .little);
    try testing.expectEqual(@as(u16, @bitCast(MemFlags.fromAlign(4))), orig_flags);

    // Invalid closed enum(u3) AddrSpace values 5, 6, 7 in bits [6..9) and non-zero _pad bit 9.
    const bad_raw_flags = [_]u16{
        @as(u16, 5) << 6,
        @as(u16, 6) << 6,
        @as(u16, 7) << 6,
        @as(u16, 1) << 9,
        0xffff,
    };
    for (bad_raw_flags) |bad_flags| {
        const mutated = try gpa.dupe(u8, wire);
        defer gpa.free(mutated);
        std.mem.writeInt(u16, mutated[flags_off..][0..2], bad_flags, .little);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, mutated));
    }
}

test "accel_seam: decodeFunc strictly bounds-checks br_if, br_table, ExtraRange, SlotId, BlockId, sym_id, and InstId" {
    const gpa = testing.allocator;

    // 1. OOB br_if.payload
    {
        var f = Func.init("oob_br_if", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.appendInst(gpa, bb0, .br_if, .void, .{ .br_if = .{ .cond = c, .payload = 999 } });
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }

    // 2. OOB br_table.payload
    {
        var f = Func.init("oob_br_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.appendInst(gpa, bb0, .br_table, .void, .{ .br_table = .{ .val = k, .payload = 123 } });
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }

    // 3. OOB ExtraRange on .ret
    {
        var f = Func.init("oob_extra_range", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .ret, .void, .{ .ret = .{ .vals = .{ .start = 0, .len = 4 } } });
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }

    // 4. OOB Stack SlotId & OOB GPU Shared SlotId
    {
        var f = Func.init("oob_stack_slot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ir.SlotId.fromIndex(0), .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }
    {
        var f = Func.init("oob_gpu_slot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = ir.SlotId.fromIndex(0), .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }

    // 5. OOB BlockId target on .jmp
    {
        var f = Func.init("oob_jmp_target", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addJmp(gpa, bb0, ir.BlockId.fromIndex(5), &.{});
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }

    // 6. OOB sym_id for .uav, .lazy_sym, and .extern_sym
    inline for (.{ ir.SymKind.uav, ir.SymKind.lazy_sym, ir.SymKind.extern_sym }) |sk| {
        var f = Func.init("oob_sym_id", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = sk, .id = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }

    // 7. OOB operand InstId (`.none` and `inst_count`)
    {
        var f = Func.init("oob_operand_none", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = .none, .b = ir.InstId.fromIndex(99) } });
        _ = try f.addRet(gpa, bb0, &.{});
        const wire = try seam.encodeRequest(gpa, &.{ .target_kind = .ptx, .entry_name = "k", .func = &f });
        defer gpa.free(wire);
        try testing.expectError(error.InvalidIrPayload, seam.decodeRequest(gpa, wire));
    }
}

test "accel_seam: FailingAllocator OOM sweep has zero leaks" {
    const gpa = testing.allocator;
    var f = try buildSampleGpuKernel(gpa);
    defer f.deinit(gpa);

    const req: seam.Request = .{
        .target_kind = .msl,
        .entry_name = "kernel_entry",
        .target_arch = "apple_m3",
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 24,
        .func = &f,
    };
    const wire = try seam.encodeRequest(gpa, &req);
    defer gpa.free(wire);

    var fail_idx: usize = 0;
    while (fail_idx < 256) : (fail_idx += 1) {
        var fa = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (seam.decodeRequest(fa.allocator(), wire)) |dec_val| {
            var dec = dec_val;
            dec.deinit(fa.allocator());
            break;
        } else |err| {
            try testing.expectEqual(error.OutOfMemory, err);
        }
    }
    try testing.expect(fail_idx > 0 and fail_idx < 256);
}

test "accel_seam: env target selection and Open-Core stub behavior when zest-accel is missing" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Environment selection parsing & conflict detection.
    {
        var env = std.process.Environ.Map.init(gpa);
        defer env.deinit();
        try testing.expectEqual(seam.EnvSelection.none, seam.selectTargetFromEnv(&env));

        try env.put("ZEST_SSA_PTX", "1");
        try testing.expectEqual(seam.EnvSelection{ .selected = .ptx }, seam.selectTargetFromEnv(&env));

        try env.put("ZEST_SSA_AMDGCN", "1");
        try testing.expectEqual(seam.EnvSelection.conflict, seam.selectTargetFromEnv(&env));
    }
    {
        var env = std.process.Environ.Map.init(gpa);
        defer env.deinit();
        try env.put("ZEST_ACCEL_TARGET", "tpu");
        try testing.expectEqual(seam.EnvSelection{ .selected = .tpu }, seam.selectTargetFromEnv(&env));

        try env.put("ZEST_ACCEL_TARGET", "bogus");
        try testing.expectEqual(seam.EnvSelection.invalid_target, seam.selectTargetFromEnv(&env));
    }

    // 2. Stub behavior: missing ZEST_ACCEL_BIN -> resolveBinary == null,
    //    compileKernel -> error.AccelPluginNotInstalled + canonical NOT_INSTALLED_MSG.
    {
        var f = try buildSampleGpuKernel(gpa);
        defer f.deinit(gpa);

        var env = std.process.Environ.Map.init(gpa);
        defer env.deinit();
        try env.put("ZEST_ACCEL_BIN", "/nonexistent/path/to/zest-accel-missing");

        const found = try seam.AccelSeam.resolveBinary(gpa, io, &env);
        try testing.expect(found == null);

        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        const req: seam.Request = .{
            .target_kind = .ptx,
            .entry_name = "main",
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 24,
            .func = &f,
        };
        try testing.expectError(
            error.AccelPluginNotInstalled,
            seam.AccelSeam.compileKernel(gpa, io, &env, &req, &diag),
        );
        try testing.expect(diag != null);
        try testing.expectEqualStrings(seam.NOT_INSTALLED_MSG, diag.?);
    }

    // 3. Unset ZEST_ACCEL_BIN with empty PATH also resolves to null (unless a sibling
    //    `zest-accel` happens to be placed next to the test runner).
    {
        var env = std.process.Environ.Map.init(gpa);
        defer env.deinit();
        try env.put("PATH", "");
        const found = try seam.AccelSeam.resolveBinary(gpa, io, &env);
        defer if (found) |p| gpa.free(p);
        try testing.expect(found == null);
    }
}

test "accel_seam: end-to-end subprocess pipe framing, concurrency deadlock freedom & caps" {
    if (builtin.os.tag == .windows) return; // POSIX shell mock scripts

    const gpa = testing.allocator;
    const io = testing.io;
    var f = try buildSampleGpuKernel(gpa);
    defer f.deinit(gpa);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const ok_payload = "MOCK_COMPILED_PTX_ARTIFACT_V1";
    const ok_zacr = try seam.encodeResponse(gpa, &.{
        .status = .ok,
        .artifact_bytes = ok_payload,
        .diag_msg = "",
    });
    defer gpa.free(ok_zacr);
    try tmp.dir.writeFile(io, .{ .sub_path = "ok.zacr", .data = ok_zacr });

    const lic_zacr = try seam.encodeResponse(gpa, &.{
        .status = .license_required,
        .artifact_bytes = "",
        .diag_msg = "Commercial license key missing",
    });
    defer gpa.free(lic_zacr);
    try tmp.dir.writeFile(io, .{ .sub_path = "lic.zacr", .data = lic_zacr });

    var tmp_abs_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_abs_len = try tmp.dir.realPath(io, &tmp_abs_buf);
    const tmp_abs = tmp_abs_buf[0..tmp_abs_len];

    const writeScript = struct {
        fn write(dir: std.Io.Dir, io_arg: std.Io, name: []const u8, body: []const u8) !void {
            const file = try dir.createFile(io_arg, name, .{ .permissions = .fromMode(0o755) });
            defer file.close(io_arg);
            var w = file.writer(io_arg, &.{});
            try w.interface.writeAll(body);
            try w.end();
        }
    }.write;

    // Mock #1: validates `compile --abi=1` and `ZACC` magic on stdin, emits `ok.zacr`.
    const ok_script = try std.fmt.allocPrint(
        gpa,
        "#!/bin/sh\n" ++
            "if [ \"$1\" != \"compile\" ] || [ \"$2\" != \"--abi=1\" ]; then echo 'bad args' >&2; exit 2; fi\n" ++
            "magic=$(dd bs=4 count=1 2>/dev/null)\n" ++
            "cat >/dev/null\n" ++
            "if [ \"$magic\" != \"ZACC\" ]; then echo 'bad magic' >&2; exit 3; fi\n" ++
            "cat \"{s}/ok.zacr\"\n",
        .{tmp_abs},
    );
    defer gpa.free(ok_script);
    try writeScript(tmp.dir, io, "mock_ok.sh", ok_script);

    // Mock #2: returns structured `.license_required` response.
    const lic_script = try std.fmt.allocPrint(
        gpa,
        "#!/bin/sh\ncat >/dev/null\ncat \"{s}/lic.zacr\"\n",
        .{tmp_abs},
    );
    defer gpa.free(lic_script);
    try writeScript(tmp.dir, io, "mock_lic.sh", lic_script);

    // Mock #3: exits non-zero with diagnostic on stderr and empty stdout.
    try writeScript(tmp.dir, io, "mock_crash.sh", "#!/bin/sh\ncat >/dev/null\necho 'plugin crashed: out of vram' >&2\nexit 17\n");

    // Mock #4: emits valid ZACR `.ok` with empty `diag_msg`, writes stderr, and exits non-zero (Finding #7).
    const ok_nonzero_script = try std.fmt.allocPrint(
        gpa,
        "#!/bin/sh\ncat >/dev/null\necho 'late teardown failure' >&2\ncat \"{s}/ok.zacr\"\nexit 5\n",
        .{tmp_abs},
    );
    defer gpa.free(ok_nonzero_script);
    try writeScript(tmp.dir, io, "mock_ok_nonzero.sh", ok_nonzero_script);

    // Mock #5: writes >128 KiB to stderr BEFORE reading stdin, then drains stdin and emits `ok.zacr` (Finding #1a).
    const big_stderr_first_script = try std.fmt.allocPrint(
        gpa,
        "#!/bin/sh\ndd if=/dev/zero bs=1024 count=160 2>/dev/null | tr '\\0' 'E' >&2\ncat >/dev/null\ncat \"{s}/ok.zacr\"\n",
        .{tmp_abs},
    );
    defer gpa.free(big_stderr_first_script);
    try writeScript(tmp.dir, io, "mock_big_stderr_first.sh", big_stderr_first_script);

    // Mock #6: writes > MAX_STDERR_BYTES (300 KiB > 256 KiB) to stderr while emitting `ok.zacr` (Finding #1b).
    const overflow_stderr_script = try std.fmt.allocPrint(
        gpa,
        "#!/bin/sh\ndd if=/dev/zero bs=1024 count=300 2>/dev/null | tr '\\0' 'W' >&2\ncat >/dev/null\ncat \"{s}/ok.zacr\"\n",
        .{tmp_abs},
    );
    defer gpa.free(overflow_stderr_script);
    try writeScript(tmp.dir, io, "mock_overflow_stderr.sh", overflow_stderr_script);

    // Mock #7: emits > max_response_bytes on stdout (Finding #1c).
    try writeScript(
        tmp.dir,
        io,
        "mock_huge_stdout.sh",
        "#!/bin/sh\ndd if=/dev/zero bs=1024 count=256 2>/dev/null\n",
    );

    const ok_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_ok.sh" });
    defer gpa.free(ok_bin);
    const lic_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_lic.sh" });
    defer gpa.free(lic_bin);
    const crash_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_crash.sh" });
    defer gpa.free(crash_bin);
    const ok_nonzero_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_ok_nonzero.sh" });
    defer gpa.free(ok_nonzero_bin);
    const big_stderr_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_big_stderr_first.sh" });
    defer gpa.free(big_stderr_bin);
    const overflow_stderr_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_overflow_stderr.sh" });
    defer gpa.free(overflow_stderr_bin);
    const huge_stdout_bin = try std.fs.path.join(gpa, &.{ tmp_abs, "mock_huge_stdout.sh" });
    defer gpa.free(huge_stdout_bin);

    const req: seam.Request = .{
        .target_kind = .ptx,
        .entry_name = "main",
        .target_arch = "sm_89",
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 24,
        .func = &f,
    };

    // 1. Resolve via ZEST_ACCEL_BIN + compileKernel end-to-end.
    {
        var env = std.process.Environ.Map.init(gpa);
        defer env.deinit();
        try env.put("ZEST_ACCEL_BIN", ok_bin);

        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        const artifact = try seam.AccelSeam.compileKernel(gpa, io, &env, &req, &diag);
        defer gpa.free(artifact);
        try testing.expectEqualStrings(ok_payload, artifact);
        try testing.expect(diag == null);
    }

    // 2. Structured `.license_required` error surfaces diagnostic cleanly.
    {
        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        try testing.expectError(
            error.AccelLicenseRequired,
            seam.AccelSeam.compileKernelWithBinary(gpa, io, lic_bin, &req, &diag),
        );
        try testing.expect(diag != null);
        try testing.expectEqualStrings("Commercial license key missing", diag.?);
    }

    // 3. Non-zero exit without ZACR envelope surfaces stderr cleanly.
    {
        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        try testing.expectError(
            error.AccelProcessFailed,
            seam.AccelSeam.compileKernelWithBinary(gpa, io, crash_bin, &req, &diag),
        );
        try testing.expect(diag != null);
        try testing.expectEqualStrings("plugin crashed: out of vram", diag.?);
    }

    // 4. `.ok` with empty `diag_msg` + non-zero exit populates `diag_out` from stderr (Finding #7).
    {
        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        try testing.expectError(
            error.AccelProcessFailed,
            seam.AccelSeam.compileKernelWithBinary(gpa, io, ok_nonzero_bin, &req, &diag),
        );
        try testing.expect(diag != null);
        try testing.expectEqualStrings("late teardown failure", diag.?);
    }

    // 5. Large >128 KiB ZACC request + mock writing >128 KiB to stderr BEFORE reading stdin (Finding #1a).
    {
        var big_f = Func.init("big_kernel", .{ .ptr_bits = 64, .endian = .little });
        defer big_f.deinit(gpa);
        const bb0 = try big_f.addBlock(gpa);
        // >128 KiB encoded wire payload via 16,000 instructions.
        var prev = try big_f.addIconst(gpa, bb0, .i64, 1);
        for (0..16_000) |i| {
            const c = try big_f.addIconst(gpa, bb0, .i64, i + 2);
            prev = try big_f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = prev, .b = c } });
        }
        _ = try big_f.addRet(gpa, bb0, &.{});
        const big_req: seam.Request = .{
            .target_kind = .ptx,
            .entry_name = "big_kernel",
            .func = &big_f,
        };
        const check_wire = try seam.encodeRequest(gpa, &big_req);
        try testing.expect(check_wire.len > 128 * 1024);
        gpa.free(check_wire);

        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        const artifact = try seam.AccelSeam.compileKernelWithBinary(gpa, io, big_stderr_bin, &big_req, &diag);
        defer gpa.free(artifact);
        try testing.expectEqualStrings(ok_payload, artifact);
    }

    // 6. Mock writing > MAX_STDERR_BYTES (300 KiB) to stderr still succeeds without deadlock or truncating stdout (Finding #1b).
    {
        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        const artifact = try seam.AccelSeam.compileKernelWithBinary(gpa, io, overflow_stderr_bin, &req, &diag);
        defer gpa.free(artifact);
        try testing.expectEqualStrings(ok_payload, artifact);
    }

    // 7. Mock exceeding `max_response_bytes` returns `error.ResponseTooLarge` with clean FD teardown (Finding #1c).
    {
        var diag: ?[]u8 = null;
        defer if (diag) |d| gpa.free(d);
        try testing.expectError(
            error.ResponseTooLarge,
            seam.AccelSeam.compileKernelWithBinaryLimits(gpa, io, huge_stdout_bin, &req, &diag, .{
                .max_response_bytes = 64 * 1024,
                .max_stderr_bytes = seam.MAX_STDERR_BYTES,
            }),
        );
        try testing.expect(diag != null);
    }
}
