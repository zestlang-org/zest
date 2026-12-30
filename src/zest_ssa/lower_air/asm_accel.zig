//! Inline assembly recognition (portable compiler barriers and AArch64 `std` forms)
//! and GPU intrinsic lowering (`tryLowerGpuIntrinsic`) for AIR -> ZestSSA.
//!
//! Extracted from `lower_air.zig` and re-attached to `LowerCtx` via method aliases.

const std = @import("std");

const Air = @import("../../Air.zig");
const InternPool = @import("../../InternPool.zig");
const Type = @import("../../Type.zig");
const Value = @import("../../Value.zig");

const ir = @import("../ir.zig");
const lower_air = @import("../lower_air.zig");

const InstId = ir.InstId;
const ScalarType = ir.ScalarType;
const MemFlags = ir.MemFlags;

const LowerError = lower_air.LowerError;
const LoweredVal = lower_air.LoweredVal;
const LowerCtx = lower_air.LowerCtx;
const memFlagsForAlign = LowerCtx.memFlagsForAlign;

/// Recognizes safe portable and AArch64 inline assembly forms (zero-operand volatile
/// compiler memory barriers on x86_64/AArch64, plus exact AArch64 `std` forms) and
/// lowers them to dedicated ZestSSA IR ops. Any unrecognized template, constraint, or
/// clobber fails closed with `"assembly"`.
pub fn lowerAssembly(self: *LowerCtx, inst: Air.Inst.Index, ty: Type) LowerError!void {
    const arch = self.zcu.getTarget().cpu.arch;
    if (arch != .aarch64 and arch != .x86_64) return self.fail("assembly");
    const bi = @backingInt(inst);
    const unwrapped = self.air.unwrapAsm(inst);
    const ip = &self.zcu.intern_pool;

    // Collect the set of active clobber field names without allocating.
    var has_memory_clobber = false;
    var has_x1_clobber = false;
    var has_x16_clobber = false;
    var has_v0_clobber = false;
    var has_other_clobber = false;
    {
        const clobbers_val: Value = .fromInterned(unwrapped.clobbers);
        const clobbers_ty = clobbers_val.typeOf(self.zcu);
        var space: Value.BigIntSpace = undefined;
        const clobbers_bi = clobbers_val.toBigInt(&space, self.zcu);
        const limb_bits = @bitSizeOf(std.math.big.Limb);
        for (0..clobbers_ty.structFieldCount(self.zcu)) |field_idx| {
            if (field_idx / limb_bits >= clobbers_bi.limbs.len) break;
            const bit: u1 = @truncate(clobbers_bi.limbs[field_idx / limb_bits] >> @intCast(field_idx % limb_bits));
            if (bit == 0) continue;
            const cname = clobbers_ty.structFieldName(field_idx, self.zcu).toSlice(ip) orelse {
                has_other_clobber = true;
                break;
            };
            if (std.mem.eql(u8, cname, "memory")) {
                has_memory_clobber = true;
            } else if (std.mem.eql(u8, cname, "x1")) {
                has_x1_clobber = true;
            } else if (std.mem.eql(u8, cname, "x16")) {
                has_x16_clobber = true;
            } else if (std.mem.eql(u8, cname, "v0")) {
                has_v0_clobber = true;
            } else {
                has_other_clobber = true;
                break;
            }
        }
    }
    if (has_other_clobber) return self.fail("assembly");

    const src_trimmed = std.mem.trim(u8, unwrapped.source, " \t\r\n");

    // Portable Form 0 (x86_64 + AArch64): Zero-operand volatile compiler memory barrier
    // `asm volatile ("" ::: .{ .memory = true })`. Blocks IR load/store forwarding, DSE,
    // LICM, scheduling, and ISel memory fusion while lowering to 0 machine instructions.
    if (src_trimmed.len == 0 and
        unwrapped.is_volatile and
        ty.toIntern() == .void_type and
        unwrapped.outputs.len == 0 and
        unwrapped.inputs.len == 0 and
        has_memory_clobber and
        !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
    {
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .compiler_barrier, .void, .{ .none = {} });
        self.vals[bi] = .void;
        return;
    }

    if (arch == .x86_64) {
        if (!has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber) {
            return lowerX86Assembly(self, bi, ty, unwrapped);
        }
        return self.fail("assembly");
    }

    if (arch != .aarch64) return self.fail("assembly");

    // Form 1: Empty volatile compiler barrier (`std.mem.doNotOptimizeAway`).
    if (src_trimmed.len == 0 and
        unwrapped.is_volatile and
        ty.toIntern() == .void_type and
        unwrapped.outputs.len == 0 and
        unwrapped.inputs.len == 1 and
        !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
    {
        var in_it = unwrapped.iterateInputs();
        const inp = in_it.next().?;
        const is_ok_constraint = std.mem.eql(u8, inp.constraint, "r") or
            std.mem.eql(u8, inp.constraint, "m") or
            std.mem.eql(u8, inp.constraint, "rm");
        if (!is_ok_constraint) return self.fail("assembly");
        const in_ty = self.air.typeOf(inp.operand, ip);
        if (self.mapScalarType(in_ty) == null) return self.fail("assembly");
        const v = try self.lowerScalarRef(inp.operand);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .asm_barrier, .void, .{ .un = .{ .a = v } });
        self.vals[bi] = .void;
        return;
    }

    // Form 2: `isb` instruction synchronization barrier (`std.atomic.spinLoopHint`).
    if (std.mem.eql(u8, src_trimmed, "isb") and
        unwrapped.is_volatile and
        ty.toIntern() == .void_type and
        unwrapped.outputs.len == 0 and
        unwrapped.inputs.len == 0 and
        !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
    {
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .a64_isb, .void, .{ .none = {} });
        self.vals[bi] = .void;
        return;
    }

    // Form 3: `std.debug.stripInstructionPtrAuthCode` (`hint 0x07` / `xpaclri`).
    const xpaclri_lines: []const []const u8 = &.{
        "mov x16, x30",
        "mov x30, x15",
        "hint 0x07",
        "mov x15, x30",
        "mov x30, x16",
    };
    if (!unwrapped.is_volatile and
        unwrapped.outputs.len == 1 and
        unwrapped.inputs.len == 1 and
        unwrapped.outputs[0] == .none and
        !has_memory_clobber and !has_x1_clobber and has_x16_clobber and !has_v0_clobber and
        asmLinesMatchNormalized(unwrapped.source, xpaclri_lines))
    {
        const out_sty = self.mapScalarType(ty) orelse return self.fail("assembly");
        if (out_sty != .i64 and out_sty != .ptr) return self.fail("assembly");
        var out_it = unwrapped.iterateOutputs();
        const outp = out_it.next().?;
        var in_it = unwrapped.iterateInputs();
        const inp = in_it.next().?;
        if (!std.mem.eql(u8, outp.constraint, "={x15}") or !std.mem.eql(u8, inp.constraint, "{x15}")) {
            return self.fail("assembly");
        }
        const in_sty = self.mapScalarType(self.air.typeOf(inp.operand, ip)) orelse return self.fail("assembly");
        if (in_sty != out_sty) return self.fail("assembly");
        const v = try self.lowerScalarRef(inp.operand);
        const res = try self.func.appendInst(self.gpa, self.cur_bb, .a64_xpaclri, out_sty, .{ .un = .{ .a = v } });
        self.vals[bi] = .{ .scalar = res };
        return;
    }

    // Form 4: `std.debug.cpu_context.Aarch64.current()` full GPR/SP/PC snapshot.
    const capture_ctx_lines: []const []const u8 = &.{
        "stp x0, x1, [x0, #0x000]",
        "stp x2, x3, [x0, #0x010]",
        "stp x4, x5, [x0, #0x020]",
        "stp x6, x7, [x0, #0x030]",
        "stp x8, x9, [x0, #0x040]",
        "stp x10, x11, [x0, #0x050]",
        "stp x12, x13, [x0, #0x060]",
        "stp x14, x15, [x0, #0x070]",
        "stp x16, x17, [x0, #0x080]",
        "stp x18, x19, [x0, #0x090]",
        "stp x20, x21, [x0, #0x0a0]",
        "stp x22, x23, [x0, #0x0b0]",
        "stp x24, x25, [x0, #0x0c0]",
        "stp x26, x27, [x0, #0x0d0]",
        "stp x28, x29, [x0, #0x0e0]",
        "str x30, [x0, #0x0f0]",
        "mov x1, sp",
        "str x1, [x0, #0x0f8]",
        "adr x1, .",
        "str x1, [x0, #0x100]",
    };
    if (unwrapped.is_volatile and
        ty.toIntern() == .void_type and
        unwrapped.outputs.len == 0 and
        unwrapped.inputs.len == 1 and
        has_memory_clobber and has_x1_clobber and !has_x16_clobber and !has_v0_clobber and
        asmLinesMatchNormalized(unwrapped.source, capture_ctx_lines))
    {
        var in_it = unwrapped.iterateInputs();
        const inp = in_it.next().?;
        if (!std.mem.eql(u8, inp.constraint, "{x0}")) return self.fail("assembly");
        const in_sty = self.mapScalarType(self.air.typeOf(inp.operand, ip)) orelse return self.fail("assembly");
        if (in_sty != .ptr) return self.fail("assembly");
        const base = try self.lowerScalarRef(inp.operand);
        _ = try self.func.appendInst(self.gpa, self.cur_bb, .a64_capture_context, .void, .{ .un = .{ .a = base } });
        self.vals[bi] = .void;
        return;
    }

    // Form 5: `std.crypto.sha2` AArch64 SHA-256 message schedule update (`sha256su0` + `sha256su1`).
    const sha256_su_lines: []const []const u8 = &.{
        "sha256su0.4s %[w0_3], %[w4_7]",
        "sha256su1.4s %[w0_3], %[w8_11], %[w12_15]",
    };
    if (self.zcu.getTarget().cpu.has(.aarch64, .sha2) and
        !unwrapped.is_volatile and
        unwrapped.outputs.len == 1 and
        unwrapped.inputs.len == 4 and
        unwrapped.outputs[0] == .none and
        !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber and
        asmLinesMatchNormalized(unwrapped.source, sha256_su_lines))
    {
        const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
        if (vt.sty != .v128 or vt.elem != .i32) return self.fail("assembly");
        var out_it = unwrapped.iterateOutputs();
        const outp = out_it.next().?;
        var in_it = unwrapped.iterateInputs();
        const in0 = in_it.next().?;
        const in1 = in_it.next().?;
        const in2 = in_it.next().?;
        const in3 = in_it.next().?;
        if (!std.mem.eql(u8, outp.constraint, "=&w") or
            !std.mem.eql(u8, outp.name, "w0_3") or
            !std.mem.eql(u8, in0.constraint, "0") or
            !std.mem.eql(u8, in1.constraint, "w") or
            !std.mem.eql(u8, in1.name, "w4_7") or
            !std.mem.eql(u8, in2.constraint, "w") or
            !std.mem.eql(u8, in2.name, "w8_11") or
            !std.mem.eql(u8, in3.constraint, "w") or
            !std.mem.eql(u8, in3.name, "w12_15"))
        {
            return self.fail("assembly");
        }
        const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
        const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
        const t2 = self.mapVectorType(self.air.typeOf(in2.operand, ip)) orelse return self.fail("assembly");
        const t3 = self.mapVectorType(self.air.typeOf(in3.operand, ip)) orelse return self.fail("assembly");
        if (t0.sty != .v128 or t0.elem != .i32 or
            t1.sty != .v128 or t1.elem != .i32 or
            t2.sty != .v128 or t2.elem != .i32 or
            t3.sty != .v128 or t3.elem != .i32)
        {
            return self.fail("assembly");
        }
        const w0_3 = try self.lowerScalarRef(in0.operand);
        const w4_7 = try self.lowerScalarRef(in1.operand);
        const w8_11 = try self.lowerScalarRef(in2.operand);
        const w12_15 = try self.lowerScalarRef(in3.operand);
        const tmp = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256su0, .v128, .{
            .bin = .{ .a = w0_3, .b = w4_7 },
        });
        const res = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256su1, .v128, .{
            .fma = .{ .a = tmp, .b = w8_11, .c = w12_15 },
        });
        self.vals[bi] = .{ .scalar = res };
        return;
    }

    // Form 6: `std.crypto.sha2` AArch64 SHA-256 compression round (`sha256h` + `sha256h2`).
    // Lowers directly to pure SSA ops without clobbering `v0`.
    const sha256_h_lines: []const []const u8 = &.{
        "mov.4s v0, %[x]",
        "sha256h.4s %[x], %[y], %[w]",
        "sha256h2.4s %[y], v0, %[w]",
    };
    if (self.zcu.getTarget().cpu.has(.aarch64, .sha2) and
        unwrapped.is_volatile and
        ty.toIntern() == .void_type and
        unwrapped.outputs.len == 2 and
        unwrapped.inputs.len == 3 and
        unwrapped.outputs[0] != .none and
        unwrapped.outputs[1] != .none and
        !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and has_v0_clobber and
        asmLinesMatchNormalized(unwrapped.source, sha256_h_lines))
    {
        var out_it = unwrapped.iterateOutputs();
        const out_x = out_it.next().?;
        const out_y = out_it.next().?;
        var in_it = unwrapped.iterateInputs();
        const in_x = in_it.next().?;
        const in_y = in_it.next().?;
        const in_w = in_it.next().?;
        if (!std.mem.eql(u8, out_x.constraint, "=w") or
            !std.mem.eql(u8, out_x.name, "x") or
            !std.mem.eql(u8, out_y.constraint, "=w") or
            !std.mem.eql(u8, out_y.name, "y") or
            !std.mem.eql(u8, in_x.constraint, "0") or
            !std.mem.eql(u8, in_y.constraint, "1") or
            !std.mem.eql(u8, in_w.constraint, "w") or
            !std.mem.eql(u8, in_w.name, "w"))
        {
            return self.fail("assembly");
        }
        const x_ptr_ty = self.air.typeOf(out_x.operand, ip);
        const y_ptr_ty = self.air.typeOf(out_y.operand, ip);
        if (!self.isSupportedScalarPtr(x_ptr_ty) or !self.isSupportedScalarPtr(y_ptr_ty)) {
            return self.fail("assembly");
        }
        const x_ty = self.air.typeOf(in_x.operand, ip);
        const y_ty = self.air.typeOf(in_y.operand, ip);
        const w_ty = self.air.typeOf(in_w.operand, ip);
        const vx = self.mapVectorType(x_ty) orelse return self.fail("assembly");
        const vy = self.mapVectorType(y_ty) orelse return self.fail("assembly");
        const vw = self.mapVectorType(w_ty) orelse return self.fail("assembly");
        if (vx.sty != .v128 or vx.elem != .i32 or
            vy.sty != .v128 or vy.elem != .i32 or
            vw.sty != .v128 or vw.elem != .i32)
        {
            return self.fail("assembly");
        }
        const x_ptr = try self.lowerScalarRef(out_x.operand);
        const y_ptr = try self.lowerScalarRef(out_y.operand);
        const x_in = try self.lowerScalarRef(in_x.operand);
        const y_in = try self.lowerScalarRef(in_y.operand);
        const w_in = try self.lowerScalarRef(in_w.operand);
        const x_new = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256h, .v128, .{
            .fma = .{ .a = x_in, .b = y_in, .c = w_in },
        });
        const y_new = try self.func.appendInst(self.gpa, self.cur_bb, .a64_sha256h2, .v128, .{
            .fma = .{ .a = y_in, .b = x_in, .c = w_in },
        });
        const x_flags = memFlagsForAlign(x_ptr_ty.ptrAlignment(self.zcu).toByteUnits() orelse 1, x_ptr_ty.isVolatilePtr(self.zcu));
        const y_flags = memFlagsForAlign(y_ptr_ty.ptrAlignment(self.zcu).toByteUnits() orelse 1, y_ptr_ty.isVolatilePtr(self.zcu));
        try self.emitStoreVal(x_ptr, 0, x_ty, .{ .scalar = x_new }, x_flags, false);
        try self.emitStoreVal(y_ptr, 0, y_ty, .{ .scalar = y_new }, y_flags, false);
        self.vals[bi] = .void;
        return;
    }

    // Forms 7–14: ARMv8-A `+aes` / `+pmull` crypto inline assembly in
    // `std.crypto.aes.armcrypto` and `std.crypto.ghash_polyval`.
    if (self.zcu.getTarget().cpu.has(.aarch64, .aes) and
        !unwrapped.is_volatile and
        !has_memory_clobber and !has_x1_clobber and !has_x16_clobber and !has_v0_clobber)
    {
        const aes_enc_lines: []const []const u8 = &.{
            "mov %[out].16b, %[in].16b",
            "aese %[out].16b, %[zero].16b",
            "aesmc %[out].16b, %[out].16b",
        };
        const aes_enc_last_lines: []const []const u8 = &.{
            "mov %[out].16b, %[in].16b",
            "aese %[out].16b, %[zero].16b",
        };
        const aes_dec_lines: []const []const u8 = &.{
            "mov %[out].16b, %[in].16b",
            "aesd %[out].16b, %[zero].16b",
            "aesimc %[out].16b, %[out].16b",
        };
        const aes_dec_last_lines: []const []const u8 = &.{
            "mov %[out].16b, %[in].16b",
            "aesd %[out].16b, %[zero].16b",
        };
        const aes_imc_lines: []const []const u8 = &.{
            "aesimc %[out].16b, %[in].16b",
        };
        const aes_imc_rk_lines: []const []const u8 = &.{
            "aesimc %[inv_rk].16b, %[rk].16b",
        };
        const pmull_lines: []const []const u8 = &.{
            "pmull %[out].1q, %[x].1d, %[y].1d",
        };
        const pmull2_lines: []const []const u8 = &.{
            "pmull2 %[out].1q, %[x].2d, %[y].2d",
        };
        const drc128_lines: []const []const u8 = &.{
            "movi %[v2].4s, %[rc]",
            "tbl %[v4].16b, {%[t].16b}, %[mask].16b",
            "ext %[r].16b, %[zero].16b, %[t].16b, #12",
            "aese %[v4].16b, %[zero].16b",
            "eor %[v2].16b, %[r].16b, %[v2].16b",
            "ext %[r].16b, %[zero].16b, %[r].16b, #12",
            "eor %[v1].16b, %[v2].16b, %[t].16b",
            "ext %[v3].16b, %[zero].16b, %[r].16b, #12",
            "eor %[v1].16b, %[v1].16b, %[r].16b",
            "eor %[r].16b, %[v1].16b, %[v3].16b",
            "eor %[r].16b, %[r].16b, %[v4].16b",
        };
        const drc256_lines: []const []const u8 = &.{
            "movi %[v2].4s, %[rc]",
            "tbl %[v4].16b, {%[t].16b}, %[mask].16b",
            "ext %[r].16b, %[zero].16b, %[tx].16b, #12",
            "aese %[v4].16b, %[zero].16b",
            "eor %[v1].16b, %[tx].16b, %[r].16b",
            "ext %[r].16b, %[zero].16b, %[r].16b, #12",
            "eor %[v1].16b, %[v1].16b, %[r].16b",
            "ext %[v3].16b, %[zero].16b, %[r].16b, #12",
            "eor %[v1].16b, %[v1].16b, %[v2].16b",
            "eor %[v1].16b, %[v1].16b, %[v3].16b",
            "eor %[r].16b, %[v1].16b, %[v4].16b",
        };

        // Forms 7–10: `Block.{encrypt, encryptLast, decrypt, decryptLast}`.
        const AesRoundKind = enum { enc, enc_last, dec, dec_last };
        const aes_round: ?AesRoundKind = if (unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none) blk: {
            if (asmLinesMatchNormalized(unwrapped.source, aes_enc_lines)) break :blk .enc;
            if (asmLinesMatchNormalized(unwrapped.source, aes_enc_last_lines)) break :blk .enc_last;
            if (asmLinesMatchNormalized(unwrapped.source, aes_dec_lines)) break :blk .dec;
            if (asmLinesMatchNormalized(unwrapped.source, aes_dec_last_lines)) break :blk .dec_last;
            break :blk null;
        } else null;
        if (aes_round) |kind| {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const in1 = in_it.next().?;
            if (!std.mem.eql(u8, outp.constraint, "=&x") or !std.mem.eql(u8, outp.name, "out") or
                !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, "in") or
                !std.mem.eql(u8, in1.constraint, "x") or !std.mem.eql(u8, in1.name, "zero"))
            {
                return self.fail("assembly");
            }
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
            if (t0.sty != .v128 or t1.sty != .v128) return self.fail("assembly");
            const in_v = try self.lowerScalarRef(in0.operand);
            const zero_v = try self.lowerScalarRef(in1.operand);
            const round_op: ir.Opcode = switch (kind) {
                .enc, .enc_last => .a64_aese,
                .dec, .dec_last => .a64_aesd,
            };
            const stage1 = try self.func.appendInst(self.gpa, self.cur_bb, round_op, .v128, .{
                .bin = .{ .a = in_v, .b = zero_v },
            });
            const res = switch (kind) {
                .enc => try self.func.appendInst(self.gpa, self.cur_bb, .a64_aesmc, .v128, .{ .un = .{ .a = stage1 } }),
                .dec => try self.func.appendInst(self.gpa, self.cur_bb, .a64_aesimc, .v128, .{ .un = .{ .a = stage1 } }),
                .enc_last, .dec_last => stage1,
            };
            self.vals[bi] = .{ .scalar = res };
            return;
        }

        // Form 11: `Block.invMixColumns` and `KeySchedule.invert` (`aesimc`).
        const is_imc_block = unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and unwrapped.outputs[0] == .none and
            asmLinesMatchNormalized(unwrapped.source, aes_imc_lines);
        const is_imc_rk = !is_imc_block and unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and unwrapped.outputs[0] == .none and
            asmLinesMatchNormalized(unwrapped.source, aes_imc_rk_lines);
        if (is_imc_block or is_imc_rk) {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const exp_out_name: []const u8 = if (is_imc_block) "out" else "inv_rk";
            const exp_in_name: []const u8 = if (is_imc_block) "in" else "rk";
            if (!std.mem.eql(u8, outp.constraint, "=x") or !std.mem.eql(u8, outp.name, exp_out_name) or
                !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, exp_in_name))
            {
                return self.fail("assembly");
            }
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            if (t0.sty != .v128) return self.fail("assembly");
            const in_v = try self.lowerScalarRef(in0.operand);
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .a64_aesimc, .v128, .{ .un = .{ .a = in_v } });
            self.vals[bi] = .{ .scalar = res };
            return;
        }

        // Form 12: `std.crypto.ghash_polyval.clmulPmull` (`pmull` / `pmull2`).
        const is_pmull = unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none and
            asmLinesMatchNormalized(unwrapped.source, pmull_lines);
        const is_pmull2 = !is_pmull and unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none and
            asmLinesMatchNormalized(unwrapped.source, pmull2_lines);
        if (is_pmull or is_pmull2) {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const in1 = in_it.next().?;
            if (!std.mem.eql(u8, outp.constraint, "=w") or !std.mem.eql(u8, outp.name, "out") or
                !std.mem.eql(u8, in0.constraint, "w") or !std.mem.eql(u8, in0.name, "x") or
                !std.mem.eql(u8, in1.constraint, "w") or !std.mem.eql(u8, in1.name, "y"))
            {
                return self.fail("assembly");
            }
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
            if (t0.sty != .v128 or t1.sty != .v128) return self.fail("assembly");
            const x_v = try self.lowerScalarRef(in0.operand);
            const y_v = try self.lowerScalarRef(in1.operand);
            const pmull_op: ir.Opcode = if (is_pmull2) .a64_pmull2 else .a64_pmull;
            const res = try self.func.appendInst(self.gpa, self.cur_bb, pmull_op, .v128, .{
                .bin = .{ .a = x_v, .b = y_v },
            });
            self.vals[bi] = .{ .scalar = res };
            return;
        }

        // Forms 13 & 14: `KeySchedule.drc128` and `KeySchedule.drc256` key-expansion steps.
        // Lowered directly to pure SSA ops (`vsplat`, `a64_tbl`, `a64_ext12`, `a64_aese`, `vbin .bit_xor`).
        const is_drc128 = unwrapped.outputs.len == 5 and unwrapped.inputs.len == 4 and
            unwrapped.outputs[0] == .none and
            unwrapped.outputs[1] != .none and unwrapped.outputs[2] != .none and
            unwrapped.outputs[3] != .none and unwrapped.outputs[4] != .none and
            asmLinesMatchNormalized(unwrapped.source, drc128_lines);
        const is_drc256 = !is_drc128 and unwrapped.outputs.len == 5 and unwrapped.inputs.len == 5 and
            unwrapped.outputs[0] == .none and
            unwrapped.outputs[1] != .none and unwrapped.outputs[2] != .none and
            unwrapped.outputs[3] != .none and unwrapped.outputs[4] != .none and
            asmLinesMatchNormalized(unwrapped.source, drc256_lines);
        if (is_drc128 or is_drc256) {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const out_r = out_it.next().?;
            const out_v1 = out_it.next().?;
            const out_v2 = out_it.next().?;
            const out_v3 = out_it.next().?;
            const out_v4 = out_it.next().?;
            if (!std.mem.eql(u8, out_r.constraint, "=&x") or !std.mem.eql(u8, out_r.name, "r") or
                !std.mem.eql(u8, out_v1.constraint, "=&x") or !std.mem.eql(u8, out_v1.name, "v1") or
                !std.mem.eql(u8, out_v2.constraint, "=&x") or !std.mem.eql(u8, out_v2.name, "v2") or
                !std.mem.eql(u8, out_v3.constraint, "=&x") or !std.mem.eql(u8, out_v3.name, "v3") or
                !std.mem.eql(u8, out_v4.constraint, "=&x") or !std.mem.eql(u8, out_v4.name, "v4"))
            {
                return self.fail("assembly");
            }
            const out_ptrs = [_]Air.Inst.Ref{ out_v1.operand, out_v2.operand, out_v3.operand, out_v4.operand };
            for (out_ptrs) |op_ref| {
                const pty = self.air.typeOf(op_ref, ip);
                if (!self.isSupportedScalarPtr(pty)) return self.fail("assembly");
                const cvt = self.mapVectorType(pty.childType(self.zcu)) orelse return self.fail("assembly");
                if (cvt.sty != .v128) return self.fail("assembly");
            }

            var in_it = unwrapped.iterateInputs();
            const in_rc = in_it.next().?;
            const in_t = in_it.next().?;
            const in_tx_opt = if (is_drc256) in_it.next().? else null;
            const in_zero = in_it.next().?;
            const in_mask = in_it.next().?;
            if (!std.mem.eql(u8, in_rc.constraint, "N") or !std.mem.eql(u8, in_rc.name, "rc") or
                !std.mem.eql(u8, in_t.constraint, "x") or !std.mem.eql(u8, in_t.name, "t") or
                !std.mem.eql(u8, in_zero.constraint, "x") or !std.mem.eql(u8, in_zero.name, "zero") or
                !std.mem.eql(u8, in_mask.constraint, "x") or !std.mem.eql(u8, in_mask.name, "mask"))
            {
                return self.fail("assembly");
            }
            if (in_tx_opt) |in_tx| {
                if (!std.mem.eql(u8, in_tx.constraint, "x") or !std.mem.eql(u8, in_tx.name, "tx")) {
                    return self.fail("assembly");
                }
                const tx_vt = self.mapVectorType(self.air.typeOf(in_tx.operand, ip)) orelse return self.fail("assembly");
                if (tx_vt.sty != .v128) return self.fail("assembly");
            }
            const rc_ty = self.air.typeOf(in_rc.operand, ip);
            const rc_sty = self.mapScalarType(rc_ty) orelse return self.fail("assembly");
            if (rc_sty != .i8 or self.isSignedIntType(rc_ty)) return self.fail("assembly");
            const t_vt = self.mapVectorType(self.air.typeOf(in_t.operand, ip)) orelse return self.fail("assembly");
            const z_vt = self.mapVectorType(self.air.typeOf(in_zero.operand, ip)) orelse return self.fail("assembly");
            const m_vt = self.mapVectorType(self.air.typeOf(in_mask.operand, ip)) orelse return self.fail("assembly");
            if (t_vt.sty != .v128 or z_vt.sty != .v128 or m_vt.sty != .v128) return self.fail("assembly");

            const rc_i8 = try self.lowerScalarRef(in_rc.operand);
            const rc_i32 = try self.func.appendInst(self.gpa, self.cur_bb, .zext, .i32, .{ .un = .{ .a = rc_i8 } });
            const v2_0 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                .vsplat = .{ .a = rc_i32, .elem = .i32 },
            });
            const t_v = try self.lowerScalarRef(in_t.operand);
            const tx_v = if (in_tx_opt) |in_tx| try self.lowerScalarRef(in_tx.operand) else t_v;
            const zero_v = try self.lowerScalarRef(in_zero.operand);
            const mask_v = try self.lowerScalarRef(in_mask.operand);

            // Common prefix:
            //   tbl  v4.16b, {t.16b}, mask.16b
            //   ext  r.16b, zero.16b, (t or tx).16b, #12
            //   aese v4.16b, zero.16b
            const v4_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_tbl, .v128, .{
                .bin = .{ .a = t_v, .b = mask_v },
            });
            const r_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                .bin = .{ .a = zero_v, .b = tx_v },
            });
            const v4_1 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_aese, .v128, .{
                .bin = .{ .a = v4_0, .b = zero_v },
            });

            var v1_final: InstId = .none;
            var v2_final: InstId = v2_0;
            var v3_final: InstId = .none;
            var r_final: InstId = .none;

            if (is_drc128) {
                const v2_1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = r_0, .b = v2_0 },
                });
                const r_1 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                    .bin = .{ .a = zero_v, .b = r_0 },
                });
                const v1_0 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v2_1, .b = t_v },
                });
                const v3_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                    .bin = .{ .a = zero_v, .b = r_1 },
                });
                const v1_1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_0, .b = r_1 },
                });
                const r_2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_1, .b = v3_0 },
                });
                const r_3 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = r_2, .b = v4_1 },
                });
                v1_final = v1_1;
                v2_final = v2_1;
                v3_final = v3_0;
                r_final = r_3;
            } else {
                const v1_0 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = tx_v, .b = r_0 },
                });
                const r_1 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                    .bin = .{ .a = zero_v, .b = r_0 },
                });
                const v1_1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_0, .b = r_1 },
                });
                const v3_0 = try self.func.appendInst(self.gpa, self.cur_bb, .a64_ext12, .v128, .{
                    .bin = .{ .a = zero_v, .b = r_1 },
                });
                const v1_2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_1, .b = v2_0 },
                });
                const v1_3 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_2, .b = v3_0 },
                });
                const r_2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                    .vbin = .{ .op = .bit_xor, .elem = .i8, .a = v1_3, .b = v4_1 },
                });
                v1_final = v1_3;
                v2_final = v2_0;
                v3_final = v3_0;
                r_final = r_2;
            }

            const out_vals = [_]InstId{ v1_final, v2_final, v3_final, v4_1 };
            for (out_ptrs, out_vals) |op_ref, val_id| {
                const pty = self.air.typeOf(op_ref, ip);
                const ptr_id = try self.lowerScalarRef(op_ref);
                const flags = memFlagsForAlign(pty.ptrAlignment(self.zcu).toByteUnits() orelse 1, pty.isVolatilePtr(self.zcu));
                try self.emitStoreVal(ptr_id, 0, pty.childType(self.zcu), .{ .scalar = val_id }, flags, false);
            }
            self.vals[bi] = .{ .scalar = r_final };
            return;
        }
    }

    return self.fail("assembly");
}

/// Recognizes exact x86_64 `std` hardware crypto and checksum inline assembly forms
/// (`std.hash.crc.Crc32c`, `std.crypto.ghash_polyval`, `std.crypto.aes.aesni`, and
/// `std.crypto.sha2`) and lowers them to pure ZestSSA IR ops gated on the required
/// target CPU features. Any unrecognized template, constraint, or type fails closed.
fn lowerX86Assembly(
    self: *LowerCtx,
    bi: usize,
    ty: Type,
    unwrapped: Air.UnwrappedAsm,
) LowerError!void {
    const ip = self.ip;
    const zcu = self.zcu;
    const cpu = zcu.getTarget().cpu;

    // Forms X1a/X1b/X1c: `std.hash.crc.Crc32c` (`crc32b`, `crc32q`, and 3-way `crc32q`).
    if (cpu.has(.x86, .crc32) and unwrapped.is_volatile and ty.toIntern() == .void_type) {
        const crc32b_lines: []const []const u8 = &.{"crc32b %[out], %[in]"};
        const crc32q_lines: []const []const u8 = &.{"crc32q %[out], %[in]"};
        const crc32q3_lines: []const []const u8 = &.{
            "crc32q %[out0], %[in0]",
            "crc32q %[out1], %[in1]",
            "crc32q %[out2], %[in2]",
        };
        const is_crc32b = unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and
            unwrapped.outputs[0] != .none and asmLinesMatchNormalized(unwrapped.source, crc32b_lines);
        const is_crc32q = !is_crc32b and unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and
            unwrapped.outputs[0] != .none and asmLinesMatchNormalized(unwrapped.source, crc32q_lines);
        const is_crc32q3 = !is_crc32b and !is_crc32q and unwrapped.outputs.len == 3 and unwrapped.inputs.len == 3 and
            unwrapped.outputs[0] != .none and unwrapped.outputs[1] != .none and unwrapped.outputs[2] != .none and
            asmLinesMatchNormalized(unwrapped.source, crc32q3_lines);
        if (is_crc32b or is_crc32q or is_crc32q3) {
            const count: usize = if (is_crc32q3) 3 else 1;
            const exp_in_sty: ScalarType = if (is_crc32b) .i8 else .i64;
            const out_names = if (is_crc32q3) [3][]const u8{ "in0", "in1", "in2" } else [3][]const u8{ "in", "", "" };
            const in_names = if (is_crc32q3) [3][]const u8{ "out0", "out1", "out2" } else [3][]const u8{ "out", "", "" };
            var out_it = unwrapped.iterateOutputs();
            var in_it = unwrapped.iterateInputs();
            var out_refs: [3]Air.Inst.Ref = undefined;
            var in_refs: [3]Air.Inst.Ref = undefined;
            for (0..count) |k| {
                const o = out_it.next().?;
                const i = in_it.next().?;
                if (!std.mem.eql(u8, o.constraint, "+r") or !std.mem.eql(u8, o.name, out_names[k]) or
                    !std.mem.eql(u8, i.constraint, "rm") or !std.mem.eql(u8, i.name, in_names[k]))
                {
                    return self.fail("assembly");
                }
                const out_ptr_ty = self.air.typeOf(o.operand, ip);
                if (!self.isSupportedScalarPtr(out_ptr_ty)) return self.fail("assembly");
                const acc_sty = self.mapScalarType(out_ptr_ty.childType(zcu)) orelse return self.fail("assembly");
                if (acc_sty != .i64) return self.fail("assembly");
                const val_sty = self.mapScalarType(self.air.typeOf(i.operand, ip)) orelse return self.fail("assembly");
                if (val_sty != exp_in_sty) return self.fail("assembly");
                out_refs[k] = o.operand;
                in_refs[k] = i.operand;
            }
            for (0..count) |k| {
                const ptr_ty = self.air.typeOf(out_refs[k], ip);
                const ptr_id = try self.lowerScalarRef(out_refs[k]);
                const val_id = try self.lowerScalarRef(in_refs[k]);
                const flags = memFlagsForAlign(ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1, ptr_ty.isVolatilePtr(zcu));
                const acc_old = try self.func.appendInst(self.gpa, self.cur_bb, .load, .i64, .{
                    .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                });
                const acc_new = try self.func.appendInst(self.gpa, self.cur_bb, .x86_crc32, .i64, .{
                    .bin = .{ .a = acc_old, .b = val_id },
                });
                try self.emitStoreVal(ptr_id, 0, ptr_ty.childType(zcu), .{ .scalar = acc_new }, flags, false);
            }
            self.vals[bi] = .void;
            return;
        }
    }

    if (unwrapped.is_volatile) return self.fail("assembly");

    // Form X2: `std.crypto.ghash_polyval.clmulPclmul` (`vpclmulqdq $imm, %[x], %[y], %[out]`).
    // AT&T `vpclmulqdq $imm, %[x], %[y], %[out]` maps to Intel `vpclmulqdq out, y, x, imm`,
    // so `a = y` (selected by bit 0 of `imm`) and `b = x` (selected by bit 4 of `imm`).
    if (cpu.has(.x86, .pclmul) and cpu.has(.x86, .avx) and
        unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none)
    {
        const pclmul_imm: ?u8 = blk: {
            if (asmLinesMatchNormalized(unwrapped.source, &.{"vpclmulqdq $0x00, %[x], %[y], %[out]"})) break :blk 0x00;
            if (asmLinesMatchNormalized(unwrapped.source, &.{"vpclmulqdq $0x01, %[x], %[y], %[out]"})) break :blk 0x01;
            if (asmLinesMatchNormalized(unwrapped.source, &.{"vpclmulqdq $0x10, %[x], %[y], %[out]"})) break :blk 0x10;
            if (asmLinesMatchNormalized(unwrapped.source, &.{"vpclmulqdq $0x11, %[x], %[y], %[out]"})) break :blk 0x11;
            break :blk null;
        };
        if (pclmul_imm) |imm| {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const in1 = in_it.next().?;
            if (!std.mem.eql(u8, outp.constraint, "=x") or !std.mem.eql(u8, outp.name, "out") or
                !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, "x") or
                !std.mem.eql(u8, in1.constraint, "x") or !std.mem.eql(u8, in1.name, "y"))
            {
                return self.fail("assembly");
            }
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
            if (t0.sty != .v128 or t1.sty != .v128) return self.fail("assembly");
            const x_v = try self.lowerScalarRef(in0.operand);
            const y_v = try self.lowerScalarRef(in1.operand);
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .x86_pclmulqdq, .v128, .{
                .valignr = .{ .imm = imm, .a = y_v, .b = x_v },
            });
            self.vals[bi] = .{ .scalar = res };
            return;
        }
    }

    // Forms X3a/X3b/X3c: `std.crypto.aes.aesni` (`vaesenc`/`vaesenclast`/`vaesdec`/`vaesdeclast`,
    // `vaesimc`, and `KeySchedule.drc`).
    if (cpu.has(.x86, .aes) and cpu.has(.x86, .avx)) {
        // Form X3a: 128-bit `Block` and 256-bit `BlockVec` (`+vaes`) AES rounds.
        if (unwrapped.outputs.len == 1 and unwrapped.inputs.len == 2 and unwrapped.outputs[0] == .none) {
            const aes_round: ?ir.X86AesOp = blk: {
                if (asmLinesMatchNormalized(unwrapped.source, &.{"vaesenc %[rk], %[in], %[out]"})) break :blk .enc;
                if (asmLinesMatchNormalized(unwrapped.source, &.{"vaesenclast %[rk], %[in], %[out]"})) break :blk .enclast;
                if (asmLinesMatchNormalized(unwrapped.source, &.{"vaesdec %[rk], %[in], %[out]"})) break :blk .dec;
                if (asmLinesMatchNormalized(unwrapped.source, &.{"vaesdeclast %[rk], %[in], %[out]"})) break :blk .declast;
                break :blk null;
            };
            if (aes_round) |ae_op| {
                const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
                if (vt.sty != .v128 and !(vt.sty == .v256 and cpu.has(.x86, .vaes) and cpu.has(.x86, .avx2))) {
                    return self.fail("assembly");
                }
                var out_it = unwrapped.iterateOutputs();
                const outp = out_it.next().?;
                var in_it = unwrapped.iterateInputs();
                const in0 = in_it.next().?;
                const in1 = in_it.next().?;
                if (!std.mem.eql(u8, outp.constraint, "=x") or !std.mem.eql(u8, outp.name, "out") or
                    !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, "in") or
                    !std.mem.eql(u8, in1.constraint, "x") or !std.mem.eql(u8, in1.name, "rk"))
                {
                    return self.fail("assembly");
                }
                const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
                const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
                if (t0.sty != vt.sty or t1.sty != vt.sty) return self.fail("assembly");
                const in_v = try self.lowerScalarRef(in0.operand);
                const rk_v = try self.lowerScalarRef(in1.operand);
                const res = try self.func.appendInst(self.gpa, self.cur_bb, .x86_aes, vt.sty, .{
                    .x86_aes = .{ .op = ae_op, .imm = 0, .a = in_v, .b = rk_v },
                });
                self.vals[bi] = .{ .scalar = res };
                return;
            }
        }

        // Form X3b: `Block.invMixColumns` and `KeySchedule.invert` (`vaesimc`).
        if (unwrapped.outputs.len == 1 and unwrapped.inputs.len == 1 and unwrapped.outputs[0] == .none) {
            const is_imc_block = asmLinesMatchNormalized(unwrapped.source, &.{"vaesimc %[in], %[out]"});
            const is_imc_rk = !is_imc_block and asmLinesMatchNormalized(unwrapped.source, &.{"vaesimc %[rk], %[inv_rk]"});
            if (is_imc_block or is_imc_rk) {
                const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
                if (vt.sty != .v128) return self.fail("assembly");
                var out_it = unwrapped.iterateOutputs();
                const outp = out_it.next().?;
                var in_it = unwrapped.iterateInputs();
                const in0 = in_it.next().?;
                const exp_out = if (is_imc_block) "out" else "inv_rk";
                const exp_in = if (is_imc_block) "in" else "rk";
                if (!std.mem.eql(u8, outp.constraint, "=x") or !std.mem.eql(u8, outp.name, exp_out) or
                    !std.mem.eql(u8, in0.constraint, "x") or !std.mem.eql(u8, in0.name, exp_in))
                {
                    return self.fail("assembly");
                }
                const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
                if (t0.sty != .v128) return self.fail("assembly");
                const in_v = try self.lowerScalarRef(in0.operand);
                const res = try self.func.appendInst(self.gpa, self.cur_bb, .x86_aes, .v128, .{
                    .x86_aes = .{ .op = .imc, .imm = 0, .a = in_v, .b = .none },
                });
                self.vals[bi] = .{ .scalar = res };
                return;
            }
        }

        // Form X3c: `KeySchedule.drc` (`vaeskeygenassist` + byte-shift/xor + dword broadcast).
        const drc_lines: []const []const u8 = &.{
            "vaeskeygenassist %[rc], %[t], %[s]",
            "vpslldq $4, %[tx], %[ts]",
            "vpxor %[ts], %[tx], %[r]",
            "vpslldq $8, %[r], %[ts]",
            "vpxor %[ts], %[r], %[r]",
            "vpshufd %[mask], %[s], %[ts]",
            "vpxor %[ts], %[r], %[r]",
        };
        if (unwrapped.outputs.len == 3 and unwrapped.inputs.len == 4 and
            unwrapped.outputs[0] == .none and unwrapped.outputs[1] != .none and unwrapped.outputs[2] != .none and
            asmLinesMatchNormalized(unwrapped.source, drc_lines))
        {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const out_r = out_it.next().?;
            const out_s = out_it.next().?;
            const out_ts = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in_rc = in_it.next().?;
            const in_t = in_it.next().?;
            const in_tx = in_it.next().?;
            const in_mask = in_it.next().?;
            if (!std.mem.eql(u8, out_r.constraint, "=&x") or !std.mem.eql(u8, out_r.name, "r") or
                !std.mem.eql(u8, out_s.constraint, "=&x") or !std.mem.eql(u8, out_s.name, "s") or
                !std.mem.eql(u8, out_ts.constraint, "=&x") or !std.mem.eql(u8, out_ts.name, "ts") or
                !std.mem.eql(u8, in_rc.constraint, "n") or !std.mem.eql(u8, in_rc.name, "rc") or
                !std.mem.eql(u8, in_t.constraint, "x") or !std.mem.eql(u8, in_t.name, "t") or
                !std.mem.eql(u8, in_tx.constraint, "x") or !std.mem.eql(u8, in_tx.name, "tx") or
                !std.mem.eql(u8, in_mask.constraint, "n") or !std.mem.eql(u8, in_mask.name, "mask"))
            {
                return self.fail("assembly");
            }
            const rc_ip = in_rc.operand.toInterned() orelse return self.fail("assembly");
            const mask_ip = in_mask.operand.toInterned() orelse return self.fail("assembly");
            const rc_val = Value.fromInterned(rc_ip);
            const mask_val = Value.fromInterned(mask_ip);
            if (rc_val.typeOf(zcu).zigTypeTag(zcu) != .int or rc_val.isUndef(zcu) or
                mask_val.typeOf(zcu).zigTypeTag(zcu) != .int or mask_val.isUndef(zcu))
            {
                return self.fail("assembly");
            }
            const rc_u64 = rc_val.getUnsignedInt(zcu) orelse return self.fail("assembly");
            const mask_u64 = mask_val.getUnsignedInt(zcu) orelse return self.fail("assembly");
            if (rc_u64 > 255 or (mask_u64 != 0xaa and mask_u64 != 0xff)) return self.fail("assembly");
            const s_ptr_ty = self.air.typeOf(out_s.operand, ip);
            const ts_ptr_ty = self.air.typeOf(out_ts.operand, ip);
            if (!self.isSupportedScalarPtr(s_ptr_ty) or !self.isSupportedScalarPtr(ts_ptr_ty)) return self.fail("assembly");
            const s_cvt = self.mapVectorType(s_ptr_ty.childType(zcu)) orelse return self.fail("assembly");
            const ts_cvt = self.mapVectorType(ts_ptr_ty.childType(zcu)) orelse return self.fail("assembly");
            const t_vt = self.mapVectorType(self.air.typeOf(in_t.operand, ip)) orelse return self.fail("assembly");
            const tx_vt = self.mapVectorType(self.air.typeOf(in_tx.operand, ip)) orelse return self.fail("assembly");
            if (s_cvt.sty != .v128 or ts_cvt.sty != .v128 or t_vt.sty != .v128 or tx_vt.sty != .v128) {
                return self.fail("assembly");
            }

            const t_v = try self.lowerScalarRef(in_t.operand);
            const tx_v = try self.lowerScalarRef(in_tx.operand);
            const s_v = try self.func.appendInst(self.gpa, self.cur_bb, .x86_aes, .v128, .{
                .x86_aes = .{ .op = .keygenassist, .imm = @intCast(rc_u64), .a = t_v, .b = .none },
            });
            const zero_v = try self.func.appendInst(self.gpa, self.cur_bb, .vzero, .v128, .{ .none = {} });
            // `vpslldq $4, tx` == `vpalignr $12, zero, tx`; `vpslldq $8, r0` == `vpalignr $8, zero, r0`.
            const ts0 = try self.func.appendInst(self.gpa, self.cur_bb, .valignr, .v128, .{
                .valignr = .{ .imm = 12, .a = tx_v, .b = zero_v },
            });
            const r0 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                .vbin = .{ .op = .bit_xor, .elem = .i8, .a = tx_v, .b = ts0 },
            });
            const ts1 = try self.func.appendInst(self.gpa, self.cur_bb, .valignr, .v128, .{
                .valignr = .{ .imm = 8, .a = r0, .b = zero_v },
            });
            const r1 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                .vbin = .{ .op = .bit_xor, .elem = .i8, .a = r0, .b = ts1 },
            });
            // `vpshufd $0xff` broadcasts lane 3; `vpshufd $0xaa` broadcasts lane 2.
            const lane: u8 = if (mask_u64 == 0xff) 3 else 2;
            const s_lane = try self.func.appendInst(self.gpa, self.cur_bb, .vextract, .i32, .{
                .vextract = .{ .elem = .i32, .lane = lane, .a = s_v },
            });
            const ts2 = try self.func.appendInst(self.gpa, self.cur_bb, .vsplat, .v128, .{
                .vsplat = .{ .elem = .i32, .a = s_lane },
            });
            const r2 = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                .vbin = .{ .op = .bit_xor, .elem = .i8, .a = r1, .b = ts2 },
            });
            const s_ptr = try self.lowerScalarRef(out_s.operand);
            const ts_ptr = try self.lowerScalarRef(out_ts.operand);
            const s_flags = memFlagsForAlign(s_ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1, s_ptr_ty.isVolatilePtr(zcu));
            const ts_flags = memFlagsForAlign(ts_ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1, ts_ptr_ty.isVolatilePtr(zcu));
            try self.emitStoreVal(s_ptr, 0, s_ptr_ty.childType(zcu), .{ .scalar = s_v }, s_flags, false);
            try self.emitStoreVal(ts_ptr, 0, ts_ptr_ty.childType(zcu), .{ .scalar = ts2 }, ts_flags, false);
            self.vals[bi] = .{ .scalar = r2 };
            return;
        }
    }

    // Forms X4a/X4b: `std.crypto.sha2` x86_64 SHA-NI message schedule & 2-round compression.
    if (cpu.has(.x86, .sha) and cpu.has(.x86, .avx2)) {
        const sha_msg_lines: []const []const u8 = &.{
            "sha256msg1 %[w4_7], %[tmp]",
            "vpalignr $0x4, %[w8_11], %[w12_15], %[result]",
            "paddd %[tmp], %[result]",
            "sha256msg2 %[w12_15], %[result]",
        };
        if (unwrapped.outputs.len == 2 and unwrapped.inputs.len == 4 and
            unwrapped.outputs[0] != .none and unwrapped.outputs[1] == .none and
            asmLinesMatchNormalized(unwrapped.source, sha_msg_lines))
        {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const out_tmp = out_it.next().?;
            const out_res = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const in1 = in_it.next().?;
            const in2 = in_it.next().?;
            const in3 = in_it.next().?;
            if (!std.mem.eql(u8, out_tmp.constraint, "=&x") or !std.mem.eql(u8, out_tmp.name, "tmp") or
                !std.mem.eql(u8, out_res.constraint, "=&x") or !std.mem.eql(u8, out_res.name, "result") or
                !std.mem.eql(u8, in0.constraint, "0") or
                !std.mem.eql(u8, in1.constraint, "x") or !std.mem.eql(u8, in1.name, "w4_7") or
                !std.mem.eql(u8, in2.constraint, "x") or !std.mem.eql(u8, in2.name, "w8_11") or
                !std.mem.eql(u8, in3.constraint, "x") or !std.mem.eql(u8, in3.name, "w12_15"))
            {
                return self.fail("assembly");
            }
            const tmp_ptr_ty = self.air.typeOf(out_tmp.operand, ip);
            if (!self.isSupportedScalarPtr(tmp_ptr_ty)) return self.fail("assembly");
            const tmp_cvt = self.mapVectorType(tmp_ptr_ty.childType(zcu)) orelse return self.fail("assembly");
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
            const t2 = self.mapVectorType(self.air.typeOf(in2.operand, ip)) orelse return self.fail("assembly");
            const t3 = self.mapVectorType(self.air.typeOf(in3.operand, ip)) orelse return self.fail("assembly");
            if (tmp_cvt.sty != .v128 or t0.sty != .v128 or t1.sty != .v128 or t2.sty != .v128 or t3.sty != .v128) {
                return self.fail("assembly");
            }
            const tmp_in = try self.lowerScalarRef(in0.operand);
            const w4_7 = try self.lowerScalarRef(in1.operand);
            const w8_11 = try self.lowerScalarRef(in2.operand);
            const w12_15 = try self.lowerScalarRef(in3.operand);
            const tmp1 = try self.func.appendInst(self.gpa, self.cur_bb, .x86_sha256, .v128, .{
                .x86_sha256 = .{ .op = .msg1, .a = tmp_in, .b = w4_7, .c = .none },
            });
            // AT&T `vpalignr $0x4, %[w8_11], %[w12_15], %[result]` -> Intel `vpalignr result, w12_15, w8_11, 4`.
            const aligned = try self.func.appendInst(self.gpa, self.cur_bb, .valignr, .v128, .{
                .valignr = .{ .imm = 4, .a = w12_15, .b = w8_11 },
            });
            const sum = try self.func.appendInst(self.gpa, self.cur_bb, .vbin, .v128, .{
                .vbin = .{ .op = .add, .elem = .i32, .a = aligned, .b = tmp1 },
            });
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .x86_sha256, .v128, .{
                .x86_sha256 = .{ .op = .msg2, .a = sum, .b = w12_15, .c = .none },
            });
            const tmp_ptr = try self.lowerScalarRef(out_tmp.operand);
            const tmp_flags = memFlagsForAlign(tmp_ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1, tmp_ptr_ty.isVolatilePtr(zcu));
            try self.emitStoreVal(tmp_ptr, 0, tmp_ptr_ty.childType(zcu), .{ .scalar = tmp1 }, tmp_flags, false);
            self.vals[bi] = .{ .scalar = res };
            return;
        }

        const is_rnd_xy = unwrapped.outputs.len == 1 and unwrapped.inputs.len == 3 and unwrapped.outputs[0] == .none and
            asmLinesMatchNormalized(unwrapped.source, &.{"sha256rnds2 %[x], %[y]"});
        const is_rnd_yx = !is_rnd_xy and unwrapped.outputs.len == 1 and unwrapped.inputs.len == 3 and unwrapped.outputs[0] == .none and
            asmLinesMatchNormalized(unwrapped.source, &.{"sha256rnds2 %[y], %[x]"});
        if (is_rnd_xy or is_rnd_yx) {
            const vt = self.mapVectorType(ty) orelse return self.fail("assembly");
            if (vt.sty != .v128) return self.fail("assembly");
            var out_it = unwrapped.iterateOutputs();
            const outp = out_it.next().?;
            var in_it = unwrapped.iterateInputs();
            const in0 = in_it.next().?;
            const in1 = in_it.next().?;
            const in2 = in_it.next().?;
            const exp_out = if (is_rnd_xy) "y" else "x";
            const exp_in1 = if (is_rnd_xy) "x" else "y";
            if (!std.mem.eql(u8, outp.constraint, "=x") or !std.mem.eql(u8, outp.name, exp_out) or
                !std.mem.eql(u8, in0.constraint, "0") or
                !std.mem.eql(u8, in1.constraint, "x") or !std.mem.eql(u8, in1.name, exp_in1) or
                !std.mem.eql(u8, in2.constraint, "{xmm0}"))
            {
                return self.fail("assembly");
            }
            const t0 = self.mapVectorType(self.air.typeOf(in0.operand, ip)) orelse return self.fail("assembly");
            const t1 = self.mapVectorType(self.air.typeOf(in1.operand, ip)) orelse return self.fail("assembly");
            const t2 = self.mapVectorType(self.air.typeOf(in2.operand, ip)) orelse return self.fail("assembly");
            if (t0.sty != .v128 or t1.sty != .v128 or t2.sty != .v128) return self.fail("assembly");
            const dst_in = try self.lowerScalarRef(in0.operand);
            const src_in = try self.lowerScalarRef(in1.operand);
            const w_in = try self.lowerScalarRef(in2.operand);
            const res = try self.func.appendInst(self.gpa, self.cur_bb, .x86_sha256, .v128, .{
                .x86_sha256 = .{ .op = .rnds2, .a = dst_in, .b = src_in, .c = w_in },
            });
            self.vals[bi] = .{ .scalar = res };
            return;
        }
    }

    return self.fail("assembly");
}

/// Compares non-empty lines of `src` against `expected`, collapsing consecutive spaces/tabs
/// within each line so formatting whitespace cannot reject an exact match while any altered
/// mnemonic, register, or immediate fails closed.
fn asmLinesMatchNormalized(src: []const u8, expected: []const []const u8) bool {
    var line_it = std.mem.splitScalar(u8, src, '\n');
    var idx: usize = 0;
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (idx >= expected.len) return false;
        var got_toks = std.mem.tokenizeAny(u8, line, " \t");
        var exp_toks = std.mem.tokenizeAny(u8, expected[idx], " \t");
        while (true) {
            const g = got_toks.next();
            const e = exp_toks.next();
            if (g == null and e == null) break;
            if (g == null or e == null) return false;
            if (!std.mem.eql(u8, g.?, e.?)) return false;
        }
        idx += 1;
    }
    return idx == expected.len;
}

/// Intercepts calls to the `__zest_gpu_*` extern wrappers declared in `std.zest.gpu.intrinsics`
/// when lowering a `spirv64-vulkan` kernel, emitting `.gpu_barrier`, `.gpu_subgroup`, or
/// `.gpu_builtin` directly with zero external call in the resulting SPIR-V module.
pub fn tryLowerGpuIntrinsic(
    self: *LowerCtx,
    inst: Air.Inst.Index,
    direct_nav: ?InternPool.Nav.Index,
    fn_info: InternPool.Key.FuncType,
    args: []const Air.Inst.Ref,
) LowerError!bool {
    if (!self.is_spirv_kernel) return false;
    const nav = direct_nav orelse return false;
    const ip = self.ip;
    const zcu = self.zcu;
    const nav_obj = ip.getNav(nav);
    const ext = nav_obj.getExtern(ip) orelse return false;
    const name = nav_obj.name.toSlice(ip);
    const bi = @backingInt(inst);

    const Kind = union(enum) {
        barrier: ir.GpuBarrierKind,
        subgroup: ir.GpuSubgroupOp,
        builtin: ir.GpuBuiltin,
        f16_to_f32,
        pack_f16x2,
        pk_fma_f16,
        wg_atomic_add,
        mma_m16n8k16_f16_f32,
        mma_extract_f32,
        cp_async: ir.GpuCpAsyncMode,
        cp_async_ctl: ir.GpuCpAsyncCtl,
        ldmatrix: ir.GpuLdMatrixKind,
        ldmatrix_extract_u32,
    };
    const kind: Kind = if (std.mem.eql(u8, name, "__zest_gpu_barrier_wg"))
        .{ .barrier = .workgroup }
    else if (std.mem.eql(u8, name, "__zest_gpu_barrier_sg"))
        .{ .barrier = .subgroup }
    else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_fadd"))
        .{ .subgroup = .fadd }
    else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_fmax"))
        .{ .subgroup = .fmax }
    else if (std.mem.eql(u8, name, "__zest_gpu_quad_fadd"))
        .{ .subgroup = .quad_add }
    else if (std.mem.eql(u8, name, "__zest_gpu_quad_fmax"))
        .{ .subgroup = .quad_max }
    else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_lane_id"))
        .{ .builtin = .subgroup_lane_id }
    else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_id"))
        .{ .builtin = .subgroup_id }
    else if (std.mem.eql(u8, name, "__zest_gpu_num_subgroups"))
        .{ .builtin = .num_subgroups }
    else if (std.mem.eql(u8, name, "__zest_gpu_subgroup_size"))
        .{ .builtin = .subgroup_size }
    else if (std.mem.eql(u8, name, "__zest_gpu_f16_to_f32") or std.mem.eql(u8, name, "__zest_gpu_f16_to_f32_u16"))
        .f16_to_f32
    else if (std.mem.eql(u8, name, "__zest_gpu_pack_f16x2"))
        .pack_f16x2
    else if (std.mem.eql(u8, name, "__zest_gpu_pk_fma_f16"))
        .pk_fma_f16
    else if (std.mem.eql(u8, name, "__zest_gpu_wg_atomic_add"))
        .wg_atomic_add
    else if (std.mem.eql(u8, name, "__zest_gpu_mma_m16n8k16_f16_f32"))
        .mma_m16n8k16_f16_f32
    else if (std.mem.eql(u8, name, "__zest_gpu_mma_extract_f32"))
        .mma_extract_f32
    else if (std.mem.eql(u8, name, "__zest_gpu_cp_async_16_l2_128b"))
        .{ .cp_async = .cg_16_l2_128b }
    else if (std.mem.eql(u8, name, "__zest_gpu_cp_async_commit_group"))
        .{ .cp_async_ctl = .commit_group }
    else if (std.mem.eql(u8, name, "__zest_gpu_cp_async_wait_group"))
        .{ .cp_async_ctl = .wait_group }
    else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x4"))
        .{ .ldmatrix = .m8n8_x4 }
    else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x4_trans"))
        .{ .ldmatrix = .m8n8_x4_trans }
    else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x2"))
        .{ .ldmatrix = .m8n8_x2 }
    else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_m8n8_x2_trans"))
        .{ .ldmatrix = .m8n8_x2_trans }
    else if (std.mem.eql(u8, name, "__zest_gpu_ldmatrix_extract_u32"))
        .ldmatrix_extract_u32
    else
        return false;

    if (ext.lib_name != .none or fn_info.cc != .spirv_device or fn_info.is_var_args or fn_info.comptime_bits != 0) {
        return self.fail("gpu_intrinsic_sig");
    }
    const ret_ty: Type = .fromInterned(fn_info.return_type);

    switch (kind) {
        .barrier => |bkind| {
            if (args.len != 0 or fn_info.param_types.len != 0 or ret_ty.toIntern() != .void_type) {
                return self.fail("gpu_intrinsic_sig");
            }
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_barrier, .void, .{
                .gpu_barrier = bkind,
            });
            self.vals[bi] = .void;
            return true;
        },
        .subgroup => |sg_op| {
            if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
            const param_ty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
            if (param_ty.toIntern() != .f32_type or ret_ty.toIntern() != .f32_type) {
                return self.fail("gpu_intrinsic_sig");
            }
            if (self.air.typeOf(args[0], ip).toIntern() != .f32_type) {
                return self.fail("gpu_intrinsic_sig");
            }
            const a = try self.lowerScalarRef(args[0]);
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_subgroup, .f32, .{
                .gpu_subgroup = .{ .op = sg_op, .a = a },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .builtin => |bk| {
            if (args.len != 0 or fn_info.param_types.len != 0) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const info = ret_ty.intInfo(zcu);
            if (info.signedness != .unsigned or info.bits != 32) return self.fail("gpu_intrinsic_sig");
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_builtin, .i32, .{
                .gpu_builtin = bk,
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .f16_to_f32 => {
            if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
            const param_ty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
            if (param_ty.zigTypeTag(zcu) != .int or ret_ty.toIntern() != .f32_type) {
                return self.fail("gpu_intrinsic_sig");
            }
            const info = param_ty.intInfo(zcu);
            if (info.signedness != .unsigned or (info.bits != 16 and info.bits != 32)) {
                return self.fail("gpu_intrinsic_sig");
            }
            const a_ty = self.air.typeOf(args[0], ip);
            if (a_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const a_info = a_ty.intInfo(zcu);
            if (a_info.signedness != .unsigned or (a_info.bits != 16 and a_info.bits != 32)) {
                return self.fail("gpu_intrinsic_sig");
            }
            const a = try self.lowerScalarRef(args[0]);
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .f16_to_f32, .f32, .{
                .un = .{ .a = a },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .pack_f16x2 => {
            if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const ret_info = ret_ty.intInfo(zcu);
            if (ret_info.signedness != .unsigned or ret_info.bits != 32) return self.fail("gpu_intrinsic_sig");
            const ptypes = fn_info.param_types.get(ip);
            if (Type.fromInterned(ptypes[0]).toIntern() != .f32_type or
                Type.fromInterned(ptypes[1]).toIntern() != .f32_type)
            {
                return self.fail("gpu_intrinsic_sig");
            }
            if (self.air.typeOf(args[0], ip).toIntern() != .f32_type or
                self.air.typeOf(args[1], ip).toIntern() != .f32_type)
            {
                return self.fail("gpu_intrinsic_sig");
            }
            const lo = try self.lowerScalarRef(args[0]);
            const hi = try self.lowerScalarRef(args[1]);
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_pack_f16x2, .i32, .{
                .bin = .{ .a = lo, .b = hi },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .pk_fma_f16 => {
            if (args.len != 3 or fn_info.param_types.len != 3) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const ret_info = ret_ty.intInfo(zcu);
            if (ret_info.signedness != .unsigned or ret_info.bits != 32) return self.fail("gpu_intrinsic_sig");
            const ptypes = fn_info.param_types.get(ip);
            var ids: [3]InstId = undefined;
            for (0..3) |idx| {
                const pty: Type = .fromInterned(ptypes[idx]);
                const aty = self.air.typeOf(args[idx], ip);
                if (pty.zigTypeTag(zcu) != .int or aty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const pinfo = pty.intInfo(zcu);
                const ainfo = aty.intInfo(zcu);
                if (pinfo.signedness != .unsigned or pinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                if (ainfo.signedness != .unsigned or ainfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                ids[idx] = try self.lowerScalarRef(args[idx]);
            }
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_pk_fma_f16, .i32, .{
                .fma = .{ .a = ids[0], .b = ids[1], .c = ids[2] },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .wg_atomic_add => {
            if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const ret_info = ret_ty.intInfo(zcu);
            if (ret_info.signedness != .unsigned or ret_info.bits != 32) return self.fail("gpu_intrinsic_sig");
            const ptypes = fn_info.param_types.get(ip);
            const ptr_ty: Type = .fromInterned(ptypes[0]);
            if (!self.isSupportedScalarPtr(ptr_ty)) return self.fail("gpu_intrinsic_sig");
            const val_ty: Type = .fromInterned(ptypes[1]);
            if (val_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const val_info = val_ty.intInfo(zcu);
            if (val_info.signedness != .unsigned or val_info.bits != 32) return self.fail("gpu_intrinsic_sig");
            const flags: ir.MemFlags = .{
                .align_log2 = 2,
                .addr_space = .global,
                .is_atomic = true,
                .is_wg_uniform = true,
            };
            const ptr_id = try self.lowerScalarRef(args[0]);
            const val_id = try self.lowerScalarRef(args[1]);
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_atomic, .i32, .{
                .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ptr_id, .val = val_id },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .mma_m16n8k16_f16_f32 => {
            if (args.len != 10 or fn_info.param_types.len != 10) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const ret_info = ret_ty.intInfo(zcu);
            if (ret_info.signedness != .unsigned or ret_info.bits != 64) return self.fail("gpu_intrinsic_sig");

            const ptypes = fn_info.param_types.get(ip);
            var mma_args: [10]InstId = undefined;
            for (0..6) |idx| {
                const pty: Type = .fromInterned(ptypes[idx]);
                const aty = self.air.typeOf(args[idx], ip);
                if (pty.zigTypeTag(zcu) != .int or aty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                const pinfo = pty.intInfo(zcu);
                const ainfo = aty.intInfo(zcu);
                if (pinfo.signedness != .unsigned or pinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                if (ainfo.signedness != .unsigned or ainfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                mma_args[idx] = try self.lowerScalarRef(args[idx]);
            }
            for (6..10) |idx| {
                const pty: Type = .fromInterned(ptypes[idx]);
                const aty = self.air.typeOf(args[idx], ip);
                if (pty.toIntern() != .f32_type or aty.toIntern() != .f32_type) return self.fail("gpu_intrinsic_sig");
                mma_args[idx] = try self.lowerScalarRef(args[idx]);
            }
            const range = try self.func.addInstList(self.gpa, &mma_args);
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_mma, .i64, .{
                .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = range },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .mma_extract_f32 => {
            if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.toIntern() != .f32_type) return self.fail("gpu_intrinsic_sig");
            const ptypes = fn_info.param_types.get(ip);
            const tok_pty: Type = .fromInterned(ptypes[0]);
            const lane_pty: Type = .fromInterned(ptypes[1]);
            if (tok_pty.zigTypeTag(zcu) != .int or lane_pty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            if (tok_pty.intInfo(zcu).signedness != .unsigned or tok_pty.intInfo(zcu).bits != 64) return self.fail("gpu_intrinsic_sig");
            if (lane_pty.intInfo(zcu).signedness != .unsigned or lane_pty.intInfo(zcu).bits != 32) return self.fail("gpu_intrinsic_sig");

            const lane_u8: u8 = blk: {
                if (args[1].toInterned()) |rip| {
                    const val = Value.fromInterned(rip);
                    if (val.isUndef(zcu)) return self.fail("gpu_intrinsic_sig");
                    const lane_u64 = val.toUnsignedInt(zcu);
                    if (lane_u64 >= 4) return self.fail("gpu_intrinsic_sig");
                    break :blk @intCast(lane_u64);
                }
                const lane_id = try self.lowerScalarRef(args[1]);
                const lane_inst = self.func.instConst(lane_id);
                if (lane_inst.op != .iconst or lane_inst.data.imm64 >= 4) return self.fail("gpu_intrinsic_sig");
                break :blk @intCast(lane_inst.data.imm64);
            };

            const tok = try self.lowerScalarRef(args[0]);
            if (self.func.instConst(tok).op != .gpu_mma) return self.fail("gpu_intrinsic_sig");
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_mma_extract, .f32, .{
                .gpu_mma_extract = .{ .mma = tok, .lane = lane_u8 },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .cp_async => |mode| {
            if (args.len != 2 or fn_info.param_types.len != 2 or ret_ty.toIntern() != .void_type) {
                return self.fail("gpu_intrinsic_sig");
            }
            const ptypes = fn_info.param_types.get(ip);
            const dst_pty: Type = .fromInterned(ptypes[0]);
            const src_pty: Type = .fromInterned(ptypes[1]);
            if (!self.isSharedPtr(dst_pty) or !self.isGlobalGpuPtr(src_pty)) {
                return self.fail("gpu_intrinsic_sig");
            }
            const dst_val = try self.lowerRef(args[0]);
            const dst_sh = switch (dst_val) {
                .shared_ptr => |sp| sp.ptr,
                else => return self.fail("gpu_intrinsic_sig"),
            };
            const src_ty = self.air.typeOf(args[1], ip);
            if (!self.isGlobalGpuPtr(src_ty)) return self.fail("gpu_intrinsic_sig");
            const src_gl = try self.lowerScalarRef(args[1]);
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_cp_async, .void, .{
                .gpu_cp_async = .{
                    .dst_shared = dst_sh,
                    .src_global = src_gl,
                    .mode = mode,
                },
            });
            self.vals[bi] = .void;
            return true;
        },
        .cp_async_ctl => |ctl_op| {
            if (ret_ty.toIntern() != .void_type) return self.fail("gpu_intrinsic_sig");
            switch (ctl_op) {
                .commit_group => {
                    if (args.len != 0 or fn_info.param_types.len != 0) return self.fail("gpu_intrinsic_sig");
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_cp_async_ctl, .void, .{
                        .gpu_cp_async_ctl = .{ .op = .commit_group, .count = 0 },
                    });
                },
                .wait_group => {
                    if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
                    const cnt_pty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
                    if (cnt_pty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
                    const cinfo = cnt_pty.intInfo(zcu);
                    if (cinfo.signedness != .unsigned or cinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
                    const count_u8: u8 = blk: {
                        if (args[0].toInterned()) |rip| {
                            const val = Value.fromInterned(rip);
                            if (val.isUndef(zcu)) return self.fail("gpu_intrinsic_sig");
                            const n_u64 = val.toUnsignedInt(zcu);
                            if (n_u64 > std.math.maxInt(u8)) return self.fail("gpu_intrinsic_sig");
                            break :blk @intCast(n_u64);
                        }
                        const cnt_id = try self.lowerScalarRef(args[0]);
                        const cnt_inst = self.func.instConst(cnt_id);
                        if (cnt_inst.op != .iconst or cnt_inst.data.imm64 > std.math.maxInt(u8)) {
                            return self.fail("gpu_intrinsic_sig");
                        }
                        break :blk @intCast(cnt_inst.data.imm64);
                    };
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_cp_async_ctl, .void, .{
                        .gpu_cp_async_ctl = .{ .op = .wait_group, .count = count_u8 },
                    });
                },
            }
            self.vals[bi] = .void;
            return true;
        },
        .ldmatrix => |lm_kind| {
            if (args.len != 1 or fn_info.param_types.len != 1) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const ret_info = ret_ty.intInfo(zcu);
            if (ret_info.signedness != .unsigned or ret_info.bits != 64) return self.fail("gpu_intrinsic_sig");
            const ptr_pty: Type = .fromInterned(fn_info.param_types.get(ip)[0]);
            if (!self.isSharedPtr(ptr_pty)) return self.fail("gpu_intrinsic_sig");
            const ptr_val = try self.lowerRef(args[0]);
            const sh_ptr = switch (ptr_val) {
                .shared_ptr => |sp| sp.ptr,
                else => return self.fail("gpu_intrinsic_sig"),
            };
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_ldmatrix, .i64, .{
                .gpu_ldmatrix = .{ .ptr = sh_ptr, .kind = lm_kind },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
        .ldmatrix_extract_u32 => {
            if (args.len != 2 or fn_info.param_types.len != 2) return self.fail("gpu_intrinsic_sig");
            if (ret_ty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            const rinfo = ret_ty.intInfo(zcu);
            if (rinfo.signedness != .unsigned or rinfo.bits != 32) return self.fail("gpu_intrinsic_sig");
            const ptypes = fn_info.param_types.get(ip);
            const tok_pty: Type = .fromInterned(ptypes[0]);
            const lane_pty: Type = .fromInterned(ptypes[1]);
            if (tok_pty.zigTypeTag(zcu) != .int or lane_pty.zigTypeTag(zcu) != .int) return self.fail("gpu_intrinsic_sig");
            if (tok_pty.intInfo(zcu).signedness != .unsigned or tok_pty.intInfo(zcu).bits != 64) return self.fail("gpu_intrinsic_sig");
            if (lane_pty.intInfo(zcu).signedness != .unsigned or lane_pty.intInfo(zcu).bits != 32) return self.fail("gpu_intrinsic_sig");

            const tok = try self.lowerScalarRef(args[0]);
            const tok_inst = self.func.instConst(tok);
            if (tok_inst.op != .gpu_ldmatrix) return self.fail("gpu_intrinsic_sig");
            const max_lanes = tok_inst.data.gpu_ldmatrix.kind.numRegs();

            const lane_u8: u8 = blk: {
                if (args[1].toInterned()) |rip| {
                    const val = Value.fromInterned(rip);
                    if (val.isUndef(zcu)) return self.fail("gpu_intrinsic_sig");
                    const lane_u64 = val.toUnsignedInt(zcu);
                    if (lane_u64 >= max_lanes) return self.fail("gpu_intrinsic_sig");
                    break :blk @intCast(lane_u64);
                }
                const lane_id = try self.lowerScalarRef(args[1]);
                const lane_inst = self.func.instConst(lane_id);
                if (lane_inst.op != .iconst or lane_inst.data.imm64 >= max_lanes) return self.fail("gpu_intrinsic_sig");
                break :blk @intCast(lane_inst.data.imm64);
            };

            const id = try self.func.appendInst(self.gpa, self.cur_bb, .gpu_ldmatrix_extract, .i32, .{
                .gpu_ldmatrix_extract = .{ .tok = tok, .lane = lane_u8 },
            });
            self.vals[bi] = .{ .scalar = id };
            return true;
        },
    }
}

