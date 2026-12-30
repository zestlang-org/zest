//! Register allocation (M3/M9/v2), mach_licm, live-range splitting, spill-slot reuse, and coalescing tests.

const std = @import("std");
const testing = std.testing;

const cfg_mod = @import("../cfg.zig");
const ir = @import("../ir.zig");
const verify_mod = @import("../verify.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const vec_loop = @import("../vec_loop.zig");
const mach = @import("../mach.zig");
const mach_licm = @import("../mach_licm.zig");
const regalloc = @import("../regalloc.zig");
const frame_layout = @import("../arch/x86_64/frame_layout.zig");
const a64_target = @import("../arch/aarch64/target.zig");
const a64_isel = @import("../arch/aarch64/isel.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const MemFlags = ir.MemFlags;
const MockOp = helpers.MockOp;
const mock_x86_target = helpers.mock_x86_target;
const mock_arm64_target = helpers.mock_arm64_target;
const execEdits = helpers.execEdits;
const verifyAndRunAllocated = helpers.verifyAndRunAllocated;
const countBlockSpillEdits = helpers.countBlockSpillEdits;

test "M3: 2-address x86-style RA (heavy spill, tied reuse/preserve, fixed divmod, call clobbers, swap cycles)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);

    // 1. Heavy pressure (6 live values in 4 GPRs) + 2-address tied ops + same-vreg add + divmod + call + early_def
    {
        var vf = mach.VFunc.init("x86_stress", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        const b = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});

        // Create 6 simultaneously live values (> 4 allocatable GPRs -> guarantees spills + evictions!).
        const c1 = try vf.addVReg(gpa, .gp, 8);
        const c2 = try vf.addVReg(gpa, .gp, 8);
        const c3 = try vf.addVReg(gpa, .gp, 8);
        const c4 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c1, .kind = .def }}, .{ .payload = 11 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c2, .kind = .def }}, .{ .payload = 22 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c3, .kind = .def }}, .{ .payload = 33 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c4, .kind = .def }}, .{ .payload = 44 });

        // 2-address tied add where `a` stays live after! (def0 tied to use0=op[1])
        const ab = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = ab, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = a, .kind = .use },
            .{ .vreg = b, .kind = .use },
        }, .{});

        // 2-address same-vreg add: `dbl = ab + ab` while `ab` also stays live.
        const dbl = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = dbl, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = ab, .kind = .use },
            .{ .vreg = ab, .kind = .use },
        }, .{});

        // Call with SWAPPED fixed ABI args: pass (b in r0, a in r1)! Clobbers caller-saved (r0, r1).
        const call_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = call_res, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
            .clobbers_fp = mock_x86_target.fp_caller_saved,
        });

        // Fixed-reg divmod: call_res (r0) / c1 (r2) -> quot(r0), rem(r1).
        const quot = try vf.addVReg(gpa, .gp, 8);
        const rem = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.divmod), &.{
            .{ .vreg = quot, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = rem, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = call_res, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = c1, .kind = .use, .constraint = .{ .fixed = r2 } },
        }, .{ .clobbers_gp = r0.mask() | r1.mask() });

        // early_def test: must NOT alias c2 or c3!
        const mixed = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.early_mix), &.{
            .{ .vreg = mixed, .kind = .early_def },
            .{ .vreg = c2, .kind = .use },
            .{ .vreg = c3, .kind = .use },
        }, .{});

        // Sum EVERYTHING (forces all 6+ live values including pre-call a, b, c2, c3, c4, ab, dbl to survive!).
        const s1 = try vf.addVReg(gpa, .gp, 8);
        const s2 = try vf.addVReg(gpa, .gp, 8);
        const s3 = try vf.addVReg(gpa, .gp, 8);
        const s4 = try vf.addVReg(gpa, .gp, 8);
        const s5 = try vf.addVReg(gpa, .gp, 8);
        const s6 = try vf.addVReg(gpa, .gp, 8);
        const s7 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = quot, .kind = .use }, .{ .vreg = rem, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = mixed, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s2, .kind = .use }, .{ .vreg = c4, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s4, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s3, .kind = .use }, .{ .vreg = dbl, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s5, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s4, .kind = .use }, .{ .vreg = ab, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s6, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s5, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s7, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s6, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});

        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = s7, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Must have used callee-saved regs AND allocated spill slots under 4-GPR pressure!
        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expect(alloc.spill_slots.len > 0);

        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 17 }, &.{});
        // Expected: a=5, b=17 -> ab=22, dbl=44, call=17*10+5=175, quot=175/11=15, rem=175%11=10,
        // mixed=(22^0x55)+33*7 = 67+231 = 298, c4=44 -> sum = 15+10+298+44+44+22+5+17 = 455.
        try testing.expectEqual(@as(u64, 455), got);
    }

    // 2. Loop with block-param swap cycle (including spill-to-spill swap!) + duplicate critical edge!
    {
        var vf = mach.VFunc.init("x86_loop_swap_and_dup_edge", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_body = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;
        vf.block(bb_body).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const x0 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = x0, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        const p2_init = try vf.addVReg(gpa, .gp, 8);
        const p3_init = try vf.addVReg(gpa, .gp, 8);
        const p4_init = try vf.addVReg(gpa, .gp, 8);
        const p5_init = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p2_init, .kind = .def }}, .{ .payload = 100 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p3_init, .kind = .def }}, .{ .payload = 200 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p4_init, .kind = .def }}, .{ .payload = 300 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p5_init, .kind = .def }}, .{ .payload = 400 });

        // 6 loop-carried params (> 4 GPRs -> guarantees spilled loop params swapped on backedge!).
        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const a_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const b_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const c_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const d_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const e_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);

        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, x0, p2_init, p3_init, p4_init, p5_init });

        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_body, &.{});
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{ a_p, b_p });

        // Body: increment i, rotate (a,b,c,d,e) -> (b,c,d,e,a+1) on backedge!
        const i_next = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = i_next, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        const a_plus = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = a_plus, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = a_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        // Rotate 5-cycle across reg + spill locations!
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_body, bb_hdr, &.{ i_next, b_p, c_p, d_p, e_p, a_plus });

        // Exit: return (out_a * 1000 + out_b).
        const out_a = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const out_b = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const k1000 = try vf.addVReg(gpa, .gp, 8);
        const scaled = try vf.addVReg(gpa, .gp, 8);
        const total = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k1000, .kind = .def }}, .{ .payload = 1000 });
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.mul2), &.{ .{ .vreg = scaled, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = out_a, .kind = .use }, .{ .vreg = k1000, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add2), &.{ .{ .vreg = total, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = scaled, .kind = .use }, .{ .vreg = out_b, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = total, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Start: (50, 100, 200, 300, 400). After 7 iterations of (b, c, d, e, a+1):
        // iter 1: (100, 200, 300, 400, 51)
        // iter 2: (200, 300, 400, 51, 101)
        // iter 3: (300, 400, 51, 101, 201)
        // iter 4: (400, 51, 101, 201, 301)
        // iter 5: (51, 101, 201, 301, 401)
        // iter 6: (101, 201, 301, 401, 52)
        // iter 7: (201, 301, 401, 52, 102) -> out_a=201, out_b=301 -> 201301!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 7, 50 }, &.{});
        try testing.expectEqual(@as(u64, 201301), got);
    }

    // 3. Duplicate critical edge `br_if cond, join(x, y), join(y, x)`!
    {
        var vf = mach.VFunc.init("dup_critical_edge", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_join = try vf.addBlock(gpa);
        const cond = try vf.addVReg(gpa, .gp, 8);
        const x = try vf.addVReg(gpa, .gp, 8);
        const y = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = cond, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = x, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = y, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });

        const ja = try vf.addBlockParam(gpa, bb_join, .gp, 8);
        const jb = try vf.addBlockParam(gpa, bb_join, .gp, 8);
        try vf.addEdge(gpa, bb0, bb_join, &.{ x, y });
        try vf.addEdge(gpa, bb0, bb_join, &.{ y, x });

        const res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_join, @backingInt(MockOp.sub2), &.{
            .{ .vreg = res, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = ja, .kind = .use },
            .{ .vreg = jb, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_join, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = res, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Both duplicate edges must have been split into trampoline blocks!
        try testing.expectEqual(@as(usize, 4), vf.blocks.items.len);
        try testing.expectEqual(@as(u64, 30), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 1, 50, 20 }, &.{}));
        try testing.expectEqual(@as(u64, 0 -% @as(u64, 30)), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 0, 50, 20 }, &.{}));
    }
}

test "M3: 3-address ARM64-style RA (3-input madd3 all spilled, mixed GP+FP loop, call)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const f0 = mach.PhysReg.fromIndex(0);

    var vf = mach.VFunc.init("arm64_3addr_mixed_gp_fp", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_hdr).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const base = try vf.addVReg(gpa, .gp, 8);
    const fp_init = try vf.addVReg(gpa, .fp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = base, .kind = .def, .constraint = .{ .fixed = r1 } },
        .{ .vreg = fp_init, .kind = .def, .constraint = .{ .fixed = f0 } },
    }, .{});

    // Create 7 GP constants (> 6 ARM64 mock GPRs) so some MUST spill, then feed 3 of them into `madd3`.
    var cs: [7]mach.VReg = undefined;
    for (0..7) |i| {
        cs[i] = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = cs[i], .kind = .def },
        }, .{ .payload = @intCast(i + 2) });
    }
    const fstep = try vf.addVReg(gpa, .fp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.fmov_imm), &.{.{ .vreg = fstep, .kind = .def }}, .{ .payload = 3 });

    const zero = try vf.addVReg(gpa, .gp, 8);
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });

    // Call clobbers r0..r2 and f0..f1; fp_init, fstep, n, base, cs[0..7] all live across it!
    const c_res = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = c_res, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = base, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = cs[0], .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_arm64_target.gp_caller_saved,
        .clobbers_fp = mock_arm64_target.fp_caller_saved,
    });

    // 3-input 3-address madd3 using values that were forced to spill!
    const m1 = try vf.addVReg(gpa, .gp, 8);
    const m2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.madd3), &.{
        .{ .vreg = m1, .kind = .def },
        .{ .vreg = cs[4], .kind = .use },
        .{ .vreg = cs[5], .kind = .use },
        .{ .vreg = cs[6], .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.madd3), &.{
        .{ .vreg = m2, .kind = .def },
        .{ .vreg = cs[1], .kind = .use },
        .{ .vreg = cs[2], .kind = .use },
        .{ .vreg = cs[3], .kind = .use },
    }, .{});
    const init_sum = try vf.addVReg(gpa, .gp, 8);
    const init_sum2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = init_sum, .kind = .def }, .{ .vreg = m1, .kind = .use }, .{ .vreg = m2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = init_sum2, .kind = .def }, .{ .vreg = init_sum, .kind = .use }, .{ .vreg = c_res, .kind = .use } }, .{});

    const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const g_acc = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const f_acc = try vf.addBlockParam(gpa, bb_hdr, .fp, 8);

    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, init_sum2, fp_init });

    // Self-loop with mixed GP + FP accumulators!
    const g_next = try vf.addVReg(gpa, .gp, 8);
    const f_next = try vf.addVReg(gpa, .fp, 8);
    const i_next = try vf.addVReg(gpa, .gp, 8);
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{ .{ .vreg = g_next, .kind = .def }, .{ .vreg = g_acc, .kind = .use }, .{ .vreg = i_p, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.fadd3), &.{ .{ .vreg = f_next, .kind = .def }, .{ .vreg = f_acc, .kind = .use }, .{ .vreg = fstep, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{ .{ .vreg = i_next, .kind = .def }, .{ .vreg = i_p, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cond, .kind = .def }, .{ .vreg = i_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, g_next, f_next });
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{f_next});

    const f_out = try vf.addBlockParam(gpa, bb_exit, .fp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_fp), &.{
        .{ .vreg = f_out, .kind = .use, .constraint = .{ .fixed = f0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    try testing.expect(alloc.used_callee_saved_fp != 0);
    // fp_init=100, n=5 iterations adding fstep=3 -> 115!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 7 }, &.{100});
    try testing.expectEqual(@as(u64, 115), got);
}

test "M3: TargetDesc validation, parallel-copy spill-only cycle, and negative checks" {
    const gpa = testing.allocator;

    // Invalid TargetDesc: scratch overlaps allocatable
    {
        var bad = mock_x86_target;
        bad.scratch_gp = mach.PhysReg.fromIndex(0);
        try testing.expectError(error.InvalidTargetDesc, bad.validate());
    }
    // Invalid TargetDesc: caller/callee overlap
    {
        var bad = mock_x86_target;
        bad.gp_callee_saved |= 1;
        try testing.expectError(error.InvalidTargetDesc, bad.validate());
    }
    // Direct unit test of pure spill-to-spill 3-cycle in resolveParallelCopies!
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendSlice(gpa, &.{
            .{ .size = 8, .alignment = 8 },
            .{ .size = 8, .alignment = 8 },
            .{ .size = 8, .alignment = 8 },
        });
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        const s0 = mach.SpillSlot.fromIndex(0);
        const s1 = mach.SpillSlot.fromIndex(1);
        const s2 = mach.SpillSlot.fromIndex(2);
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .spill = s1 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s1 }, .src = .{ .spill = s2 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s2 }, .src = .{ .spill = s0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        // Execute edits on concrete spill memory and verify exact 3-cycle rotation!
        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem);
        mem[0] = 111;
        mem[1] = 222;
        mem[2] = 333;
        execEdits(null, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 222), mem[0]);
        try testing.expectEqual(@as(u64, 333), mem[1]);
        try testing.expectEqual(@as(u64, 111), mem[2]);
    }
    // Negative: tied constraint pointing to non-use operand
    {
        var vf = mach.VFunc.init("bad_tied", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v0 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = v0, .kind = .def, .constraint = .{ .tied = 0 } },
        }, .{});
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
    }
}

test "M3: Neon adversarial review regressions (all 7 findings)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);
    const r3 = mach.PhysReg.fromIndex(3);
    const r4_scratch = mock_x86_target.scratch_gp;

    // Finding 1: resolveParallelCopies must NOT overwrite src before writing dst == scratch!
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.append(gpa, .{ .size = 8, .alignment = 8 });
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        // r0 <- spill0, scratch <- r0: scratch MUST get old r0 (100), r0 MUST get spill0 (200)!
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = r0 }, .src = .{ .spill = mach.SpillSlot.fromIndex(0) }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r4_scratch }, .src = .{ .reg = r0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem);
        gp[0] = 100;
        mem[0] = 200;
        execEdits(null, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 200), gp[0]);
        try testing.expectEqual(@as(u64, 100), gp[r4_scratch.index()]);
    }
    {
        // Cycle r0 <-> r1 PLUS scratch <- r0!
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = r0 }, .src = .{ .reg = r1 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r1 }, .src = .{ .reg = r0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r4_scratch }, .src = .{ .reg = r0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, @max(slots.items.len, 1));
        defer gpa.free(mem);
        gp[0] = 11;
        gp[1] = 22;
        execEdits(null, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 22), gp[0]);
        try testing.expectEqual(@as(u64, 11), gp[1]);
        try testing.expectEqual(@as(u64, 11), gp[r4_scratch.index()]);
    }

    // Finding 2: early_def must NOT be assigned a register clobbered by its own instruction!
    {
        var vf = mach.VFunc.init("early_def_clobber", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        const b = try vf.addVReg(gpa, .gp, 8);
        const out = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        // Clobbers r0, r1, r2 — only r3 is safe for early_def `out`!
        const mix_id = try vf.appendInst(gpa, bb0, @backingInt(MockOp.early_mix), &.{
            .{ .vreg = out, .kind = .early_def },
            .{ .vreg = a, .kind = .use },
            .{ .vreg = b, .kind = .use },
        }, .{ .clobbers_gp = r0.mask() | r1.mask() | r2.mask() });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        const mix_op_start = vf.insts.items[mix_id.index()].operands.start;
        try testing.expectEqual(r3, alloc.operand_regs[mix_op_start]);
        try testing.expectEqual(@as(u64, (10 ^ 0x55) + 3 * 7), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 10, 3 }, &.{}));
    }

    // Finding 3: used_callee_saved_gp must include callee-saved regs clobbered via inst.clobbers_gp!
    {
        var vf = mach.VFunc.init("clobber_callee_saved", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{ .payload = 7, .clobbers_gp = r3.mask() }); // r3 is callee-saved!
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & r3.mask()) != 0);
    }

    // Finding 4: splitCriticalEdges must count implicit function-entry edge into bb0!
    {
        var vf = mach.VFunc.init("backedge_to_bb0", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        const c = try vf.addBlockParam(gpa, bb0, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{
            .{ .vreg = c, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb0, &.{c});
        try vf.addEdge(gpa, bb0, bb_exit, &.{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = zero, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const splits = try mach.splitCriticalEdges(gpa, &vf);
        try testing.expectEqual(@as(u32, 1), splits);
        try testing.expect(vf.blockConst(bb0).succs.items[0].target != bb0);
    }

    // Finding 5: u32 addition overflow in validateVFunc must return error, not panic/wrap!
    {
        var vf = mach.VFunc.init("u32_overflow_ops", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        try vf.insts.append(gpa, .{
            .arch_op = @backingInt(MockOp.jmp),
            .operands = .{ .start = std.math.maxInt(u32), .len = 2 },
        });
        try vf.block(bb0).insts.append(gpa, mach.VInstId.fromIndex(0));
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
    }
    {
        var vf = mach.VFunc.init("u32_overflow_edge", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        try vf.block(bb0).succs.append(gpa, .{
            .target = bb0,
            .args = .{ .start = std.math.maxInt(u32), .len = 2 },
        });
        try testing.expectError(error.InvalidEdge, regalloc.allocate(gpa, &vf));
    }

    // Finding 6: 1-succ block whose terminator has `.use` operands + non-empty edge_args must split!
    {
        var vf = mach.VFunc.init("single_succ_term_use", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const x = try vf.addVReg(gpa, .gp, 8);
        const p = try vf.addBlockParam(gpa, bb1, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = x, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = x, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb1, &.{x});
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = p, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const splits = try mach.splitCriticalEdges(gpa, &vf);
        try testing.expectEqual(@as(u32, 1), splits);
        try testing.expect(vf.blockConst(bb0).succs.items[0].target != bb1);
    }

    // Finding 7: validateVFunc must reject tied-to-fixed vs fixed-def collision AND duplicate def of same VReg (before mutating vfunc)!
    {
        var vf = mach.VFunc.init("tied_fixed_def_collision", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const in0 = try vf.addVReg(gpa, .gp, 8);
        const d1 = try vf.addVReg(gpa, .gp, 8);
        const d2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = in0, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.divmod), &.{
            .{ .vreg = d1, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = in0, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = d2, .kind = .def, .constraint = .{ .tied = 1 } },
        }, .{});
        try vf.addEdge(gpa, bb0, bb1, &.{});
        try vf.addEdge(gpa, bb0, bb1, &.{});
        const blocks_before = vf.blocks.items.len;
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
        try testing.expectEqual(blocks_before, vf.blocks.items.len); // must not mutate vfunc!
    }
    {
        var vf = mach.VFunc.init("dup_def_same_vreg", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v0 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = v0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = v0, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
    }

    // M4 Neon Finding 6: mixed-size parallel-copy cycle (f32 byte_size=4 <-> f64 byte_size=8)
    // must save the overwritten location using the MAX byte_size of readers of that location!
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        const f0 = mach.PhysReg.fromIndex(0);
        const f1 = mach.PhysReg.fromIndex(1);
        // f0 <- f1 (f32, 4B), f1 <- f0 (f64, 8B): saving f0 into scratch MUST copy 8 bytes, not 4!
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .fp, .dst = .{ .reg = f0 }, .src = .{ .reg = f1 }, .byte_size = 4 },
            .{ .class = .fp, .dst = .{ .reg = f1 }, .src = .{ .reg = f0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        // First edit saves f0 -> scratch; its byte_size MUST be 8 (the reader's size), NOT 4!
        try testing.expect(edits.items.len >= 3);
        try testing.expectEqual(@as(u8, 8), edits.items[0].move_reg.byte_size);
    }
}

// ============================================================================
// M5: Target-Independent Byte-Slice SROA + Braun SSA Construction (`mem2reg.zig`)
// ============================================================================

test "M8: Virtual-register mach_licm hoists hoistable ops on x86 and ARM64 mock targets" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const f0 = mach.PhysReg.fromIndex(0);

    // 1. ARM64 3-addr mock target: hoist an `is_hoistable` `fmov_imm` out of a call-free loop!
    {
        var vf = mach.VFunc.init("m8_mach_licm_arm64", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const f_init = try vf.addVReg(gpa, .fp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = f_init, .kind = .def, .constraint = .{ .fixed = f0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, f_init });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .fp, 8);
        const k_fp = try vf.addVReg(gpa, .fp, 8);
        const acc_next = try vf.addVReg(gpa, .fp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        const k_inst = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.fmov_imm), &.{
            .{ .vreg = k_fp, .kind = .def },
        }, .{ .flags = .{ .is_hoistable = true }, .payload = 7 });
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.fadd3), &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = k_fp, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{
            .{ .vreg = i_next, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_next, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, acc_next });
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{acc_next});

        const out_fp = try vf.addBlockParam(gpa, bb_exit, .fp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_fp), &.{
            .{ .vreg = out_fp, .kind = .use, .constraint = .{ .fixed = f0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const st = try mach_licm.run(gpa, &vf);
        try testing.expectEqual(@as(u32, 1), st.insts_hoisted);
        // Verify `k_inst` is now in `bb0` before `jmp`!
        const bb0_insts = vf.blockConst(bb0).insts.items;
        try testing.expectEqual(k_inst, bb0_insts[bb0_insts.len - 2]);

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        // f_init=10 + 5 * 7 = 45!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{5}, &.{10});
        try testing.expectEqual(@as(u64, 45), got);
    }

    // 2. Call-containing loop: `mach_licm` must NOT hoist across a call!
    {
        var vf = mach.VFunc.init("m8_mach_licm_call_skip", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{zero});

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const k = try vf.addVReg(gpa, .gp, 8);
        const c_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = k, .kind = .def },
        }, .{ .flags = .{ .is_hoistable = true }, .payload = 42 });
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = c_res, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = i_p, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(1) } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
        });
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = c_res, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{c_res});
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{c_res});

        const out_p = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out_p, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const st = try mach_licm.run(gpa, &vf);
        try testing.expectEqual(@as(u32, 0), st.insts_hoisted);
    }
}

test "M9: RegAlloc hot-loop RPO layout, block-param coalescing, and zero-spill rematerialization" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);

    // 1. Hot-loop RPO layout: loop body (`loop_depth=1`) MUST be placed immediately after header before exit (`loop_depth=0`)!
    //    AND 6 rematerializable constants in 4-GPR mock x86 target MUST allocate with ZERO spill slots!
    {
        var vf = mach.VFunc.init("m9_remat_and_rpo", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_body = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;
        vf.block(bb_body).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});

        // 6 `is_remat` constants (> 4 GPRs!) live all the way into `bb_exit`!
        var ks: [6]mach.VReg = undefined;
        for (0..6) |i| {
            ks[i] = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
                .{ .vreg = ks[i], .kind = .def },
            }, .{ .flags = .{ .is_remat = true }, .payload = @intCast(10 + i) });
        }
        const zero = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = zero, .kind = .def },
        }, .{ .flags = .{ .is_remat = true }, .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, zero });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_body, &.{});
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{acc_p});

        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = one, .kind = .def },
        }, .{ .flags = .{ .is_remat = true }, .payload = 1 });
        const acc_next = try vf.addVReg(gpa, .gp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = acc_next, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = i_next, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_body, bb_hdr, &.{ i_next, acc_next });

        // Exit: sum all 6 rematerializable constants into `out_acc`!
        const out_acc = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        var cur_v = out_acc;
        for (0..6) |i| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add2), &.{
                .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = cur_v, .kind = .use },
                .{ .vreg = ks[i], .kind = .use },
            }, .{});
            cur_v = nxt;
        }
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = cur_v, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Hot-loop RPO layout: bb0, bb_hdr, bb_body, bb_exit (body immediately after hdr!).
        try testing.expectEqual(bb_hdr, alloc.rpo_blocks[1]);
        try testing.expectEqual(bb_body, alloc.rpo_blocks[2]);
        try testing.expectEqual(bb_exit, alloc.rpo_blocks[3]);

        // Zero spill slots allocated: all excess `is_remat` constants rematerialized!
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        var remat_count: usize = 0;
        for (alloc.vreg_homes) |h| {
            if (h == .remat) remat_count += 1;
        }
        try testing.expect(remat_count >= 5);

        // Verify concrete execution: 5 * 1 + (10+11+12+13+14+15) = 5 + 75 = 80!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{5}, &.{});
        try testing.expectEqual(@as(u64, 80), got);
    }

    // 2. ARM64 3-addr mock target: block-param coalescing eliminates backedge moves!
    {
        var vf = mach.VFunc.init("m9_arm64_coalesce", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, zero });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_next = try vf.addVReg(gpa, .gp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = i_p, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{
            .{ .vreg = i_next, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_next, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, acc_next });
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{acc_next});

        const out_p = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out_p, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // 0+1+2+3+4+5 = 15!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{6}, &.{});
        try testing.expectEqual(@as(u64, 15), got);
    }

    // 3. Lifetime-hole coalescing: `i_p` is live in `bb_exit` (post-loop), so its flat interval
    //    spans past `bb_body`, yet `i_next` MUST coalesce into `i_p`'s reg (0 backedge moves!)
    //    while `v_keep` (used AFTER `v_new` in `bb_body`) MUST NOT be clobbered!
    {
        var vf = mach.VFunc.init("m9_lifetime_hole_coalesce", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_body = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;
        vf.block(bb_body).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, zero });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_body, &.{});
        // Pass BOTH `i_p` and `acc_p` to `bb_exit` so their flat intervals extend past `bb_body`!
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{ i_p, acc_p });

        const acc_next = try vf.addVReg(gpa, .gp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add3), &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = i_p, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add3), &.{
            .{ .vreg = i_next, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_body, bb_hdr, &.{ i_next, acc_next });

        const exit_i = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const exit_acc = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const final_sum = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{
            .{ .vreg = final_sum, .kind = .def },
            .{ .vreg = exit_i, .kind = .use },
            .{ .vreg = exit_acc, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = final_sum, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Both `i_next` and `acc_next` MUST coalesce into `i_p` and `acc_p` -> 0 backedge edits!
        try testing.expect(alloc.vreg_homes[i_next.index()].eql(alloc.vreg_homes[i_p.index()]));
        try testing.expect(alloc.vreg_homes[acc_next.index()].eql(alloc.vreg_homes[acc_p.index()]));
        try testing.expectEqual(@as(usize, 0), alloc.edgeEdits(bb_body, 0).len);

        // n=6: exit_i=6, exit_acc=0+1+2+3+4+5=15 -> 21!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{6}, &.{});
        try testing.expectEqual(@as(u64, 21), got);
        // n=0: exit_i=0, exit_acc=0 -> 0!
        const got0 = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{0}, &.{});
        try testing.expectEqual(@as(u64, 0), got0);
    }

    // 4. Neon M9 #2: `resolveParallelCopies` with `scratch <- spill_0` blocking `spill_0 <- remat`
    //    and `spill_0 <- spill_1` must terminate and preserve `scratch` without clobbering it!
    {
        var vf = mach.VFunc.init("m9_neon_pcopy_scratch_remat", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const k42 = try vf.addVReg(gpa, .gp, 8);
        const remat_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = k42, .kind = .def },
        }, .{ .flags = .{ .is_remat = true }, .payload = 42 });

        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.append(gpa, .{ .size = 8, .alignment = 8 });
        try slots.append(gpa, .{ .size = 8, .alignment = 8 });
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        const scratch = mock_x86_target.scratch_gp;
        const s0 = mach.SpillSlot.fromIndex(0);
        const s1 = mach.SpillSlot.fromIndex(1);

        // Case A: `{ scratch <- s0, s0 <- remat(42) }`
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = scratch }, .src = .{ .spill = s0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .remat = remat_iid }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem);
        @memset(mem, 0);
        mem[0] = 777;
        mem[1] = 888;
        execEdits(&vf, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 777), gp[scratch.index()]);
        try testing.expectEqual(@as(u64, 42), mem[0]);

        // Case B: `{ scratch <- s0, s0 <- s1 }`
        edits.clearRetainingCapacity();
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = scratch }, .src = .{ .spill = s0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .spill = s1 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        const mem2 = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem2);
        @memset(mem2, 0);
        mem2[0] = 555;
        mem2[1] = 999;
        execEdits(&vf, edits.items, &gp, &fp, mem2);
        try testing.expectEqual(@as(u64, 555), gp[scratch.index()]);
        try testing.expectEqual(@as(u64, 999), mem2[0]);
    }
}

test "HashMap Push: mach_licm localizes hoistable+remat constants into call-free loop preheaders" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("mach_licm_localize_const", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_pre = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);

    const c_big = try vf.addVReg(gpa, .gp, 8);
    const n = try vf.addVReg(gpa, .gp, 8);
    const acc = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const next_acc = try vf.addVReg(gpa, .gp, 8);

    // bb0 defines hoistable+remat constant `c_big`, then makes a call (which would force
    // `c_big` to be evicted/rematerialized inside `bb_hdr` if not localized into `bb_pre`).
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
        .{ .vreg = c_big, .kind = .def },
    }, .{ .flags = .{ .is_remat = true, .is_hoistable = true }, .payload = 42 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_pre, &.{});

    // Dedicated preheader bb_pre -> bb_hdr(n)
    _ = try vf.appendInst(gpa, bb_pre, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_pre, bb_hdr, &.{n});

    // Call-free loop bb_hdr uses `c_big`
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_acc, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = c_big, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
        .{ .vreg = next_acc, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{next_acc});
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{});

    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = next_acc, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    const st = try mach_licm.run(gpa, &vf);
    try testing.expectEqual(@as(u32, 1), st.insts_hoisted);
    // bb_pre now holds the localized constant before its jmp!
    try testing.expectEqual(@as(usize, 2), vf.blockConst(bb_pre).insts.items.len);
    // And bb_hdr's add2 no longer uses the cross-call `c_big`!
    const add_ops = vf.instOperands(vf.blockConst(bb_hdr).insts.items[0]);
    try testing.expect(add_ops[2].vreg != c_big);
}

test "Neon #1 regression: mach_licm nested call-free loops must not OOB when localizing constants" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("mach_licm_nested_localize", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_outer_pre = try vf.addBlock(gpa);
    const bb_outer_hdr = try vf.addBlock(gpa);
    const bb_inner_pre = try vf.addBlock(gpa);
    const bb_inner_hdr = try vf.addBlock(gpa);
    const bb_outer_latch = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);

    const c_big = try vf.addVReg(gpa, .gp, 8);
    const n = try vf.addVReg(gpa, .gp, 8);
    const outer_acc = try vf.addBlockParam(gpa, bb_outer_hdr, .gp, 8);
    const inner_acc = try vf.addBlockParam(gpa, bb_inner_hdr, .gp, 8);
    const next_inner = try vf.addVReg(gpa, .gp, 8);
    const next_outer = try vf.addVReg(gpa, .gp, 8);

    // bb0 defines hoistable+remat `c_big` and makes a call, then enters nested call-free loops.
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
        .{ .vreg = c_big, .kind = .def },
    }, .{ .flags = .{ .is_remat = true, .is_hoistable = true }, .payload = 99 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_outer_pre, &.{});

    // Outer preheader -> outer header
    _ = try vf.appendInst(gpa, bb_outer_pre, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_pre, bb_outer_hdr, &.{n});

    // Outer header -> inner preheader (inside outer loop!)
    _ = try vf.appendInst(gpa, bb_outer_hdr, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_hdr, bb_inner_pre, &.{});

    // Inner preheader (inside outer loop) -> inner header
    _ = try vf.appendInst(gpa, bb_inner_pre, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_inner_pre, bb_inner_hdr, &.{outer_acc});

    // Inner loop uses `c_big`
    _ = try vf.appendInst(gpa, bb_inner_hdr, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_inner, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = inner_acc, .kind = .use },
        .{ .vreg = c_big, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_inner_hdr, @backingInt(MockOp.br_if), &.{
        .{ .vreg = next_inner, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_inner_hdr, bb_inner_hdr, &.{next_inner});
    try vf.addEdge(gpa, bb_inner_hdr, bb_outer_latch, &.{});

    // Outer latch -> outer header or exit
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_outer, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = next_inner, .kind = .use },
        .{ .vreg = n, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.br_if), &.{
        .{ .vreg = next_outer, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_latch, bb_outer_hdr, &.{next_outer});
    try vf.addEdge(gpa, bb_outer_latch, bb_exit, &.{});

    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = next_outer, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    // Must not panic OOB when outer loop processes localized vreg created by inner loop!
    const st = try mach_licm.run(gpa, &vf);
    try testing.expect(st.insts_hoisted >= 1);
}

test "ReleaseSafe regalloc: noreturn cold panic call does not force caller-saved spills in hot loop" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("noreturn_panic_no_spill", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_panic = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.blocks.items[bb_hdr.index()].loop_depth = 1;
    vf.blocks.items[bb_panic.index()].is_cold = true;

    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    const c = try vf.addVReg(gpa, .gp, 8);
    const d = try vf.addVReg(gpa, .gp, 8);
    const acc = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const next_acc = try vf.addVReg(gpa, .gp, 8);

    // Define 4 live values (fills ALL 4 GPRs: 2 caller-saved + 2 callee-saved!).
    // If the cold panic call clobbered caller-saved regs, 2 of these would have to spill!
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = a, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = b, .kind = .def }}, .{ .payload = 2 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c, .kind = .def }}, .{ .payload = 3 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = d, .kind = .def }}, .{ .payload = 4 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_hdr, &.{a});

    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_acc, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = b, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
        .{ .vreg = c, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_panic, &.{});
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{});

    // Cold 0-succ panic block with noreturn call (no uses after call!)
    _ = try vf.appendInst(gpa, bb_panic, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = b, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
        .{ .vreg = c, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(1) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });

    const out = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{
        .{ .vreg = out, .kind = .def },
        .{ .vreg = next_acc, .kind = .use },
        .{ .vreg = d, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var res = try regalloc.allocate(gpa, &vf);
    defer res.deinit(gpa);
    // Cold panic block must be sunk to the end of RPO, and 0 spill slots needed!
    try testing.expectEqual(bb_panic, res.rpo_blocks[res.rpo_blocks.len - 1]);
    try testing.expectEqual(@as(usize, 0), res.spill_slots.len);
}

test "Neon F1: regalloc sinks 0-succ non-ret panic/trap block even when placed as then-arm (si == 0) without manual is_cold" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("neon_f1_cold_trap_sink", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_trap = try vf.addBlock(gpa);
    const bb_ok = try vf.addBlock(gpa);

    const x = try vf.addVReg(gpa, .gp, 8);
    const res = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = x, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = x, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    // Deliberately put `bb_trap` FIRST (`si == 0`) with default `is_cold = false`, matching ReleaseSafe `br_if ovf, panic, ok`!
    try vf.addEdge(gpa, bb0, bb_trap, &.{});
    try vf.addEdge(gpa, bb0, bb_ok, &.{});

    // `bb_trap`: 0 successors, noreturn call (NOT `is_ret`).
    _ = try vf.appendInst(gpa, bb_trap, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = x, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });

    // `bb_ok`: normal hot continuation returning `res`.
    _ = try vf.appendInst(gpa, bb_ok, @backingInt(MockOp.mov_imm), &.{.{ .vreg = res, .kind = .def }}, .{ .payload = 2 });
    _ = try vf.appendInst(gpa, bb_ok, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = res, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);
    try testing.expectEqual(bb_ok, alloc.rpo_blocks[1]);
    try testing.expectEqual(bb_trap, alloc.rpo_blocks[alloc.rpo_blocks.len - 1]);
}

test "zest-2m3.4: exact segmented live ranges avoid false call-clobber spills across cold panic holes" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target (2 caller-saved r0,r1 + 2 callee-saved r2,r3).
    // Two values `k0, k1` live across a call -> occupy BOTH callee-saved regs (r2, r3).
    // A short temporary `tmp = k0 + k1` is tested and ONLY used again in a cold exit
    // block laid out AFTER the call block. With flat [start, end], `tmp` falsely spans
    // the call and spills; with exact segmented live ranges, `tmp` lives in a caller-saved
    // register with 0 spills!
    var vf = mach.VFunc.init("hole_cold_panic", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hot = try vf.addBlock(gpa);
    const bb_cold = try vf.addBlock(gpa);
    vf.block(bb_cold).is_cold = true;

    const k0 = try vf.addVReg(gpa, .gp, 8);
    const k1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = k0, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    const tmp = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = tmp, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = k0, .kind = .use },
        .{ .vreg = k1, .kind = .use },
    }, .{});
    const lim = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = lim, .kind = .def }}, .{ .payload = 100 });
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.cmp_lt), &.{
        .{ .vreg = cond, .kind = .def },
        .{ .vreg = tmp, .kind = .use },
        .{ .vreg = lim, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{
        .flags = .{ .is_terminator = true },
    });
    try vf.addEdge(gpa, bb0, bb_hot, &.{});
    try vf.addEdge(gpa, bb0, bb_cold, &.{});

    // Hot path has a call clobbering all caller-saved regs while k0 and k1 stay live.
    const cres = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k0, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_x86_target.gp_caller_saved,
        .clobbers_fp = mock_x86_target.fp_caller_saved,
    });
    const h1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.add2), &.{
        .{ .vreg = h1, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = cres, .kind = .use },
        .{ .vreg = k0, .kind = .use },
    }, .{});
    const h2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.add2), &.{
        .{ .vreg = h2, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = h1, .kind = .use },
        .{ .vreg = k1, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = h2, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    // Cold block (placed after bb_hot in RPO) uses `tmp`!
    _ = try vf.appendInst(gpa, bb_cold, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = tmp, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Zero spills anywhere in the function (`tmp` is dead across bb_hot's call!).
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb0));
    try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);

    // Hot path: (3*10 + 4) + 3 + 4 = 41; Cold path: 60 + 50 = 110.
    try testing.expectEqual(@as(u64, 41), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 4 }, &.{}));
    try testing.expectEqual(@as(u64, 110), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 60, 50 }, &.{}));
}

test "zest-2m3.4: call-free inner loop splits off outer call so inner loop has zero spills" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 6-GPR mock_arm64_target (3 caller-saved r0..r2, 3 callee-saved r3..r5).
    // 4 values `a, b, c, d` are live across an outer `call_fn` after a hot call-free loop `L`.
    // Only 3 callee-saved regs exist, so >= 1 of {a, b, c, d} MUST spill across the call.
    // With loop/call-boundary splitting, inside the call-free loop `L` all 4 values + loop
    // accumulator + compare temp (6 values in 6 GPRs!) live in registers with ZERO spills!
    var vf = mach.VFunc.init("split_call_free_loop", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb_entry = try vf.addBlock(gpa);
    const bb_loop = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_loop).loop_depth = 1;

    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const c = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c, .kind = .def }}, .{ .payload = 7 });
    const d = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = d, .kind = .def }}, .{ .payload = 50 });
    const init_acc = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = init_acc, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_entry, bb_loop, &.{init_acc});

    // Hot call-free loop uses a, b, c, d, acc, cond (6 values in 6 GPRs -> 0 spills if split!).
    const acc = try vf.addBlockParam(gpa, bb_loop, .gp, 8);
    const t1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add3), &.{
        .{ .vreg = t1, .kind = .def },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = a, .kind = .use },
    }, .{});
    const t2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add3), &.{
        .{ .vreg = t2, .kind = .def },
        .{ .vreg = t1, .kind = .use },
        .{ .vreg = b, .kind = .use },
    }, .{});
    const next_acc = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add3), &.{
        .{ .vreg = next_acc, .kind = .def },
        .{ .vreg = t2, .kind = .use },
        .{ .vreg = c, .kind = .use },
    }, .{});
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.cmp_lt), &.{
        .{ .vreg = cond, .kind = .def },
        .{ .vreg = next_acc, .kind = .use },
        .{ .vreg = d, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{
        .flags = .{ .is_terminator = true },
    });
    try vf.addEdge(gpa, bb_loop, bb_loop, &.{next_acc});
    try vf.addEdge(gpa, bb_loop, bb_exit, &.{next_acc});

    // Exit block has a call with a, b, c, d ALL live across it (> 3 callee-saved regs!).
    const out_acc = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    const cres = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = out_acc, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_arm64_target.gp_caller_saved,
        .clobbers_fp = mock_arm64_target.fp_caller_saved,
    });
    const s1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s1, .kind = .def }, .{ .vreg = cres, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
    const s2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s2, .kind = .def }, .{ .vreg = s1, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
    const s3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s3, .kind = .def }, .{ .vreg = s2, .kind = .use }, .{ .vreg = c, .kind = .use } }, .{});
    const s4 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s4, .kind = .def }, .{ .vreg = s3, .kind = .use }, .{ .vreg = d, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = s4, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Inside the call-free loop, ALL of {a, b, c, d, acc, cond} must stay in registers (0 spills!).
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb_loop));

    // Exact semantics: a=3, b=2, c=7, d=50 -> step=12 -> 5 iters: acc=60 >= 50 -> call_fn(60, 3) = 603 -> 603+3+2+7+50 = 665.
    try testing.expectEqual(@as(u64, 665), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 2 }, &.{}));
}

test "zest-2m3.4: live-through outer values split around high-pressure inner loop" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_arm64_target (3-address).
    // Outer loop `bb_outer` uses `o0, o1, o2` on every outer iteration; inner loop `bb_inner`
    // uses `i, s1, s2, n` (all 4 GPRs!) and does NOT use `o0, o1, o2`.
    // With loop-aware live-range splitting, `o0, o1, o2` live in registers in `bb_outer` and
    // spill ONLY across `bb_inner`, so BOTH `bb_inner` AND `bb_outer` have 0 in-block spills!
    var vf = mach.VFunc.init("split_live_through_loop", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb_entry = try vf.addBlock(gpa);
    const bb_outer = try vf.addBlock(gpa);
    const bb_inner = try vf.addBlock(gpa);
    const bb_outer_latch = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_outer).loop_depth = 1;
    vf.block(bb_inner).loop_depth = 2;
    vf.block(bb_outer_latch).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const seed = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = seed, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const z0 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = z0, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_entry, bb_outer, &.{ z0, seed, seed });

    // Outer loop computes o0, o1 from outer params (not used in inner loop, used in outer latch).
    const oi = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
    const o0 = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
    const o1 = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
    const c1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c1, .kind = .def }}, .{ .payload = 1, .flags = .{ .is_remat = true } });
    const o0_u = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.add3), &.{ .{ .vreg = o0_u, .kind = .def }, .{ .vreg = o0, .kind = .use }, .{ .vreg = c1, .kind = .use } }, .{});
    const o1_u = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.add3), &.{ .{ .vreg = o1_u, .kind = .def }, .{ .vreg = o1, .kind = .use }, .{ .vreg = o0_u, .kind = .use } }, .{});
    const iz0 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.mov_imm), &.{.{ .vreg = iz0, .kind = .def }}, .{ .payload = 0, .flags = .{ .is_remat = true } });
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer, bb_inner, &.{ iz0, iz0, iz0 });

    // Inner loop uses 4 simultaneous values: `i, s1, s2, n` (all 4 GPRs!).
    const i_p = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
    const s1_p = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
    const s2_p = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
    const s1_n = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add3), &.{ .{ .vreg = s1_n, .kind = .def }, .{ .vreg = s1_p, .kind = .use }, .{ .vreg = i_p, .kind = .use } }, .{});
    const s2_n = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add3), &.{ .{ .vreg = s2_n, .kind = .def }, .{ .vreg = s2_p, .kind = .use }, .{ .vreg = s1_n, .kind = .use } }, .{});
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1, .flags = .{ .is_remat = true } });
    const i_n = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add3), &.{ .{ .vreg = i_n, .kind = .def }, .{ .vreg = i_p, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cond, .kind = .def }, .{ .vreg = i_n, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_inner, bb_inner, &.{ i_n, s1_n, s2_n });
    try vf.addEdge(gpa, bb_inner, bb_outer_latch, &.{ s1_n, s2_n });

    // Outer latch combines inner result with outer-loop values o0_u, o1_u.
    const out1 = try vf.addBlockParam(gpa, bb_outer_latch, .gp, 8);
    const out2 = try vf.addBlockParam(gpa, bb_outer_latch, .gp, 8);
    const o0_next = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add3), &.{ .{ .vreg = o0_next, .kind = .def }, .{ .vreg = o0_u, .kind = .use }, .{ .vreg = out1, .kind = .use } }, .{});
    const o1_next = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add3), &.{ .{ .vreg = o1_next, .kind = .def }, .{ .vreg = o1_u, .kind = .use }, .{ .vreg = out2, .kind = .use } }, .{});
    const oi_one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.mov_imm), &.{.{ .vreg = oi_one, .kind = .def }}, .{ .payload = 1, .flags = .{ .is_remat = true } });
    const oi_next = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add3), &.{ .{ .vreg = oi_next, .kind = .def }, .{ .vreg = oi, .kind = .use }, .{ .vreg = oi_one, .kind = .use } }, .{});
    const o_cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = o_cond, .kind = .def }, .{ .vreg = oi_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.br_if), &.{.{ .vreg = o_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_latch, bb_outer, &.{ oi_next, o0_next, o1_next });
    try vf.addEdge(gpa, bb_outer_latch, bb_exit, &.{ o0_next, o1_next });

    const fin0 = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    const fin1 = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    const ret_v = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = ret_v, .kind = .def }, .{ .vreg = fin0, .kind = .use }, .{ .vreg = fin1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{.{ .vreg = ret_v, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Hot inner loop AND outer loop header must have ZERO in-block spill loads/stores!
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb_inner));
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb_outer));

    // Reference computation for n=3, seed=2:
    var ro0: u64 = 2;
    var ro1: u64 = 2;
    for (0..3) |_| {
        ro0 +%= 1;
        ro1 +%= ro0;
        var s1: u64 = 0;
        var s2: u64 = 0;
        for (0..3) |ii| {
            s1 +%= ii;
            s2 +%= s1;
        }
        ro0 +%= s1;
        ro1 +%= s2;
    }
    try testing.expectEqual(ro0 +% ro1, try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 2 }, &.{}));
}

test "zest-2m3.4: disjoint spilled live ranges reuse spill slots" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Two sequential regions on 4-GPR target, each with 6 simultaneously live values ->
    // 2 spills per region (4 spilled vregs total), but regions are disjoint so <= 2 spill slots!
    var vf = mach.VFunc.init("spill_slot_reuse", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    var acc = a;
    for (0..4) |phase| {
        var vs: [8]mach.VReg = undefined;
        for (0..8) |k| {
            vs[k] = try vf.addVReg(gpa, .gp, 8);
            const k_imm = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k_imm, .kind = .def }}, .{ .payload = @intCast(phase * 10 + k + 1) });
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = vs[k], .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = k_imm, .kind = .use } }, .{});
        }
        // Keep all 8 live simultaneously before folding them into `acc`.
        for (0..8) |k| {
            const next = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = next, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = vs[k], .kind = .use } }, .{});
            acc = next;
        }
    }
    const final = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = final, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{.{ .vreg = final, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Without spill-slot reuse, 4 phases x >=4 spills = >=16 slots; with reuse, <= 6 slots!
    try testing.expect(alloc.spill_slots.len <= 6);

    // Compute expected value directly.
    var exp: u64 = 5;
    for (0..4) |phase| {
        const base = exp;
        for (0..8) |k| exp +%= base +% (phase * 10 + k + 1);
    }
    exp +%= 7;
    try testing.expectEqual(exp, try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 7 }, &.{}));
}

test "zest-2m3.4: intra-block redundant spill-reload elimination kills back-to-back reloads" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target (2 caller-saved r0,r1 + 2 callee-saved r2,r3).
    // `k1, k2, sp` are all live across a `call_fn` inside `bb0`, so >= 1 (`sp`) MUST spill.
    // Right after the call, `r0, r1` are free — `u1` reloads `sp` ONCE, and `u2` (immediately
    // after `u1` using `sp` again!) must NOT emit a second `load_spill`!
    var vf = mach.VFunc.init("redundant_reload_elim", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const k1 = try vf.addVReg(gpa, .gp, 8);
    const k2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k2, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const sp = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = sp, .kind = .def }}, .{ .payload = 7 });

    // Call clobbers r0, r1; k1 and k2 (higher use weight) take callee-saved r2, r3, so `sp` spills.
    const cres = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k2, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_x86_target.gp_caller_saved,
        .clobbers_fp = mock_x86_target.fp_caller_saved,
    });

    // Two back-to-back uses of `sp` while `r1` is free!
    const v_u1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = v_u1, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = cres, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});
    const v_u2 = try vf.addVReg(gpa, .gp, 8);
    const u2_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = v_u2, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_u1, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});

    // Multiple uses of k1 and k2 so they strictly beat `sp` for callee-saved regs.
    const t1 = try vf.addVReg(gpa, .gp, 8);
    const t2 = try vf.addVReg(gpa, .gp, 8);
    const t3 = try vf.addVReg(gpa, .gp, 8);
    const t4 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = v_u2, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t1, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t2, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t4, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t3, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{.{ .vreg = t4, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Confirm `sp` was indeed spilled, and the second back-to-back use `u2_iid` eliminated its `load_spill`!
    try testing.expect(alloc.vreg_homes[sp.index()] == .spill);
    var u2_loads: usize = 0;
    for (alloc.beforeInstEdits(u2_iid)) |ed| {
        if (ed == .load_spill) u2_loads += 1;
    }
    try testing.expectEqual(@as(usize, 0), u2_loads);

    // Expected: k1=3, k2=4 => call_fn(3,4)=34; +7+7=48; +3+3+4+4 = 62.
    try testing.expectEqual(@as(u64, 62), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 4 }, &.{}));
}

test "zest-2m3.4: multi-use terminator under full live-through pressure never returns InsufficientRegisters" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target: 4 hot inner-loop values `h0..h3` are live-through `bb0` into `bb_loop`,
    // occupying ALL 4 GPRs. Meanwhile `bb0` ends in a 2-use terminator (`br_if` with 2 distinct
    // uses simulated via `ret_gp`? Wait: use a 2-use terminator inst: `br_if` with 2 uses!).
    // Even if both terminator uses are lower-weight than `h0..h3`, regalloc MUST leave enough
    // headroom at the terminator so legalization never fails with `InsufficientRegisters`!
    var vf = mach.VFunc.init("multi_use_term_pressure", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_loop = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_loop).loop_depth = 2;

    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const h0 = try vf.addVReg(gpa, .gp, 8);
    const h1 = try vf.addVReg(gpa, .gp, 8);
    const h2 = try vf.addVReg(gpa, .gp, 8);
    const h3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h0, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h1, .kind = .def }}, .{ .payload = 2 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h2, .kind = .def }}, .{ .payload = 3 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h3, .kind = .def }}, .{ .payload = 4 });
    // 2-use terminator (like x86_64 `cmp_br(a, b)`): both `a` and `b` are low-weight uses!
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{
        .{ .vreg = a, .kind = .use },
        .{ .vreg = b, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_loop, &.{});
    try vf.addEdge(gpa, bb0, bb_exit, &.{});

    // Hot depth-2 loop uses all 4 of h0..h3 heavily (beats a and b by > 1000x!).
    const s0 = try vf.addVReg(gpa, .gp, 8);
    const s1 = try vf.addVReg(gpa, .gp, 8);
    const s2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add2), &.{ .{ .vreg = s0, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = h0, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s0, .kind = .use }, .{ .vreg = h2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = h3, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.ret_gp), &.{.{ .vreg = s2, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{.{ .vreg = h0, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);
    try testing.expectEqual(@as(u64, 10), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 1, 99 }, &.{}));
    try testing.expectEqual(@as(u64, 1), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 0, 99 }, &.{}));
}

test "Regalloc v2: Edit.load_spill.foldable flag invariants (single-use vs reload-cache vs split/restore)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Build a single call-free block where `sp` spills because 4 other values (`h0, h1, h2, tmp`)
    // are simultaneously live across `sp`'s definition; then `tmp` DIES, freeing a register so
    // `u1` reloads `sp` into that free reg and `u2` HITS the reload cache! Then `killer` uses all
    // registers / overwrites the cache before isolated final use `u3`!
    // Expected:
    // - `u1`'s `load_spill` MUST have `foldable == false` (because `u2` hit the reload cache!).
    // - `u2` has 0 `load_spill`s (cache hit!).
    // - `u3`'s `load_spill` MUST have `foldable == true` (single-use reload, never cached/reused!).
    // - Every `after_inst` and `edge_edits` `load_spill` MUST have `foldable == false`!
    var vf = mach.VFunc.init("ra_v2_foldable_invariants", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    // `h0`, `h1`, `tmp`, and `a` occupy all 4 GPRs while `sp` is defined, forcing `sp` to spill.
    const h0 = try vf.addVReg(gpa, .gp, 8);
    const h1 = try vf.addVReg(gpa, .gp, 8);
    const tmp = try vf.addVReg(gpa, .gp, 8);
    const sp = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h0, .kind = .def }}, .{ .payload = 10 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h1, .kind = .def }}, .{ .payload = 11 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = tmp, .kind = .def }}, .{ .payload = 12 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = sp, .kind = .def }}, .{ .payload = 99 });

    // Heavily use `h0`, `h1`, `tmp`, `b` so all 4 win registers over `sp` (which has only 3 uses).
    var acc = a;
    for (0..4) |_| {
        for ([_]mach.VReg{ h0, h1, tmp, b }) |v| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v, .kind = .use } }, .{});
            acc = t;
        }
    }
    // `tmp` and `b` are now DEAD! Only `h0`, `h1`, and `acc` occupy 3 of 4 GPRs -> 1 GPR is FREE!

    // Back-to-back uses `u1` and `u2` of spilled `sp`: `u1` reloads `sp` into the free GPR,
    // and `u2` hits the reload cache -> MUST pin `u1`'s `load_spill.foldable = false`!
    const u1_def = try vf.addVReg(gpa, .gp, 8);
    const u1_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = u1_def, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});
    const u2_def = try vf.addVReg(gpa, .gp, 8);
    const u2_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = u2_def, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = u1_def, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});

    // Overwrite all caller-saved regs via a non-call clobbering `divmod` (clears reload cache without call-splitting!).
    const q = try vf.addVReg(gpa, .gp, 8);
    const rem = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.divmod), &.{
        .{ .vreg = q, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = rem, .kind = .def, .constraint = .{ .fixed = r1 } },
        .{ .vreg = u2_def, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = h0, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(2) } },
    }, .{ .clobbers_gp = r0.mask() | r1.mask() });

    const s1 = try vf.addVReg(gpa, .gp, 8);
    const s2 = try vf.addVReg(gpa, .gp, 8);
    const s3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = q, .kind = .use }, .{ .vreg = rem, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = h0, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s2, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});

    // Single isolated final use `u3` of spilled `sp`: MUST have `foldable == true`!
    const u3_def = try vf.addVReg(gpa, .gp, 8);
    const u3_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = u3_def, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = s3, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = u3_def, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // 1. No `after_inst` or `edge_edits` `load_spill` may ever be `foldable`.
    for (vf.blocks.items, 0..) |*blk, bi| {
        for (blk.insts.items) |iid| {
            for (alloc.afterInstEdits(iid)) |ed| {
                if (ed == .load_spill) try testing.expect(!ed.load_spill.foldable);
            }
        }
        for (0..blk.succs.items.len) |si| {
            for (alloc.edgeEdits(mach.MBlockId.fromIndex(@intCast(bi)), si)) |ed| {
                if (ed == .load_spill) try testing.expect(!ed.load_spill.foldable);
            }
        }
    }

    // 2. Confirm `sp` spilled, `u2` hit the reload cache (0 loads), `u1`'s reload was pinned
    //    `foldable == false`, and `u3`'s isolated reload is `foldable == true`!
    try testing.expect(alloc.vreg_homes[sp.index()] == .spill);
    var u1_loads: usize = 0;
    for (alloc.beforeInstEdits(u1_iid)) |ed| {
        if (ed == .load_spill) {
            try testing.expect(!ed.load_spill.foldable);
            u1_loads += 1;
        }
    }
    try testing.expectEqual(@as(usize, 1), u1_loads);

    var u2_loads: usize = 0;
    for (alloc.beforeInstEdits(u2_iid)) |ed| {
        if (ed == .load_spill) u2_loads += 1;
    }
    try testing.expectEqual(@as(usize, 0), u2_loads);

    var u3_foldable_loads: usize = 0;
    for (alloc.beforeInstEdits(u3_iid)) |ed| {
        if (ed == .load_spill and ed.load_spill.foldable) u3_foldable_loads += 1;
    }
    try testing.expectEqual(@as(usize, 1), u3_foldable_loads);

    // Exact VM execution check!
    // a=2, b=5, h0=10, h1=11, tmp=12 -> 4*(10+11+12+5) = 152; acc = 2+152 = 154.
    // u1 = 154+99 = 253; u2 = 253+99 = 352; divmod(352, 10) = (35, 2).
    // s1 = 37; s2 = 47; s3 = 58; u3 = 58 + 99 = 157!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 2, 5 }, &.{});
    try testing.expectEqual(@as(u64, 157), got);
}

test "Regalloc v2: pre-allocation phi/copy affinity bundle coalescing eliminates loop backedge copies" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Build a hot loop with a 3-step tied chain (`p_acc -> s1 -> s2 -> s3 -> backedge p_acc`)
    // where `s1` has higher weight (via extra reads) than `p_acc` and `s3`, so `s1` allocates
    // FIRST. With affinity bundle coalescing, `p_acc`, `s1`, `s2`, and `s3` share one affinity
    // group and coalesce onto the SAME physical register -> ZERO `move_reg` edits on the backedge!
    var vf = mach.VFunc.init("ra_v2_affinity_coalesce", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_hdr).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const init_v = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = init_v, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const zero = try vf.addVReg(gpa, .gp, 8);
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, init_v });

    const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const s1 = try vf.addVReg(gpa, .gp, 8);
    const s2 = try vf.addVReg(gpa, .gp, 8);
    const s3 = try vf.addVReg(gpa, .gp, 8);
    const i_next = try vf.addVReg(gpa, .gp, 8);
    const cnd = try vf.addVReg(gpa, .gp, 8);

    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = acc_p, .kind = .use }, .{ .vreg = i_p, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = s3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s2, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = i_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = i_p, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd, .kind = .def }, .{ .vreg = i_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, s3 });
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{s3});

    const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // `acc_p` and `s3` (and `i_p` and `i_next`) must coalesce onto the same physical registers!
    try testing.expect(alloc.vreg_homes[acc_p.index()].eql(alloc.vreg_homes[s3.index()]));
    try testing.expect(alloc.vreg_homes[i_p.index()].eql(alloc.vreg_homes[i_next.index()]));

    // n=5, init_v=10: sum_{i=0..4} (i + 2) = 2+3+4+5+6 = 20 -> 10 + 20 = 30!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 10 }, &.{});
    try testing.expectEqual(@as(u64, 30), got);
}

test "Regalloc v2 Neon Round 1 regression: bounded eviction must not evict multi-block remat VReg via split path" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target:
    // - `c0, c1, c2` are heavily used across `bb_loop1`, `bb_loop2`, and `bb_loop3` (occupying 3 GPRs
    //   with high local overlap weight in `bb_loop2`, so they are not evictable in `bb_loop2`).
    // - `rm` is a multi-block rematerializable VReg (`is_remat = true`, `prio_weight = weight / 8`)
    //   heavily used in `bb_loop1` (24 uses) and `bb_loop3` (24 uses) -> `prio_weight = 768`,
    //   and 0-use live-through `bb_loop2` (`rm.density` is low because it spans all 3 loops!).
    // - `r_hot` is a short single-block VReg in `bb_loop2` with 3 uses (`prio_weight = 512`,
    //   higher density than `rm`!).
    // Because Step 2 never splits remat VRegs, Step 1.5 MUST NOT evict `rm` via the partial-split
    // cost path (`rec_can_split` must require `remat_insts[rec.vreg] == .none`): `rm` must stay
    // in a physical register (NOT `.remat` across all 3 loops)!
    var vf = mach.VFunc.init("ra_v2_neon_remat_no_split_evict", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_loop1 = try vf.addBlock(gpa);
    const bb_mid1 = try vf.addBlock(gpa);
    const bb_loop2 = try vf.addBlock(gpa);
    const bb_mid2 = try vf.addBlock(gpa);
    const bb_loop3 = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_loop1).loop_depth = 1;
    vf.block(bb_loop2).loop_depth = 1;
    vf.block(bb_loop3).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const seed = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = seed, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    var cs: [3]mach.VReg = undefined;
    for (0..3) |i| {
        cs[i] = try vf.addVReg(gpa, .gp, 8);
        const k = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k, .kind = .def }}, .{ .payload = @intCast(i + 2) });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = cs[i], .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = k, .kind = .use },
            .{ .vreg = seed, .kind = .use },
        }, .{});
    }
    // Rematerializable VReg `rm` (`is_remat = true`)!
    const rm = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = rm, .kind = .def }}, .{
        .flags = .{ .is_remat = true },
        .payload = 7,
    });
    const zero = try vf.addVReg(gpa, .gp, 8);
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_loop1, &.{ zero, zero });

    // Loop 1: 24 uses of `rm` + 10 uses of each `cs[0..3]`.
    const idx1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
    const a1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
    var cur1 = a1;
    for (0..10) |_| {
        for (cs) |cv| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur1, .kind = .use }, .{ .vreg = cv, .kind = .use } }, .{});
            cur1 = nxt;
        }
    }
    for (0..24) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur1, .kind = .use }, .{ .vreg = rm, .kind = .use } }, .{});
        cur1 = nxt;
    }
    const i1_next = try vf.addVReg(gpa, .gp, 8);
    const cnd1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = i1_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx1, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd1, .kind = .def }, .{ .vreg = i1_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd1, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop1, bb_loop1, &.{ i1_next, cur1 });
    try vf.addEdge(gpa, bb_loop1, bb_mid1, &.{cur1});

    const m1 = try vf.addBlockParam(gpa, bb_mid1, .gp, 8);
    _ = try vf.appendInst(gpa, bb_mid1, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_mid1, bb_loop2, &.{ zero, m1 });

    // Loop 2: 0 uses of `rm`! Heavy uses of `cs[0..3]` (6 uses each -> overlap_w >= 768 so cs[0..3]
    // cannot be evicted!) + short high-density `r_hot` (def + 3 uses -> prio_weight = 512 < rm's 768!).
    const idx2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
    const a2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
    var cur2 = a2;
    for (0..6) |_| {
        for (cs) |cv| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur2, .kind = .use }, .{ .vreg = cv, .kind = .use } }, .{});
            cur2 = nxt;
        }
    }
    const r_hot = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
        .{ .vreg = r_hot, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = idx2, .kind = .use },
        .{ .vreg = one, .kind = .use },
    }, .{});
    for (0..2) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
            .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = cur2, .kind = .use },
            .{ .vreg = r_hot, .kind = .use },
        }, .{});
        cur2 = nxt;
    }
    const cnd2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd2, .kind = .def }, .{ .vreg = r_hot, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd2, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop2, bb_loop2, &.{ r_hot, cur2 });
    try vf.addEdge(gpa, bb_loop2, bb_mid2, &.{cur2});

    const m2 = try vf.addBlockParam(gpa, bb_mid2, .gp, 8);
    _ = try vf.appendInst(gpa, bb_mid2, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_mid2, bb_loop3, &.{ zero, m2 });

    // Loop 3: 24 uses of `rm` + 10 uses of each `cs[0..3]`.
    const idx3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
    const a3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
    var cur3 = a3;
    for (0..10) |_| {
        for (cs) |cv| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur3, .kind = .use }, .{ .vreg = cv, .kind = .use } }, .{});
            cur3 = nxt;
        }
    }
    for (0..24) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur3, .kind = .use }, .{ .vreg = rm, .kind = .use } }, .{});
        cur3 = nxt;
    }
    const i3_next = try vf.addVReg(gpa, .gp, 8);
    const cnd3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = i3_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx3, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd3, .kind = .def }, .{ .vreg = i3_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd3, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop3, bb_loop3, &.{ i3_next, cur3 });
    try vf.addEdge(gpa, bb_loop3, bb_exit, &.{cur3});

    const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // `rm` MUST stay in a physical register (NOT evicted via partial-split cost path into `.remat`!).
    try testing.expect(alloc.vreg_homes[rm.index()] == .reg);

    // n=2, seed=10 -> cs={12,13,14}, sum(cs)=39, rm=7.
    // Loop1: 2 * (10*39 + 24*7) = 2 * (390 + 168) = 1116.
    // Loop2: iter0 (6*39 + 2*1)=236, iter1 (6*39 + 2*2)=238 -> 474.
    // Loop3: 1116 -> total = 2706!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 2, 10 }, &.{});
    try testing.expectEqual(@as(u64, 2706), got);
}

// ============================================================================
// Core Zest (`-fzest`) SSA Optimization Tests (`zest-3p1`)
// ============================================================================

test "zest-8o9: Win64 ABI TargetDesc, regalloc callee-saved xmm6..xmm14, frame_layout & >4KB stack probe" {
    const gpa = testing.allocator;

    // 1. Verify exact Win64 TargetDesc register partition (mirrors `arch/x86_64/target.zig:win64_target_desc`).
    const win64_desc: mach.TargetDesc = .{
        .gp_allocatable = 0b11_1110_1111_1111, // bits 0..7 and 9..13 (excludes scratch bit 8 = r10)
        .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
        .gp_caller_saved = 0b00_0010_1100_1011, // rax, rdx, rcx, r8, r9, r11
        .gp_callee_saved = 0b11_1100_0011_0100, // rbx, rsi, rdi, r14, r15, r12, r13
        .fp_caller_saved = 0b0000_0000_0011_1111, // xmm0..xmm5
        .fp_callee_saved = 0b0111_1111_1100_0000, // xmm6..xmm14
        .scratch_gp = mach.PhysReg.fromIndex(8),
        .scratch_fp = mach.PhysReg.fromIndex(15),
    };
    try win64_desc.validate();
    try testing.expectEqual(@as(u32, 7), @popCount(win64_desc.gp_callee_saved));
    try testing.expectEqual(@as(u32, 9), @popCount(win64_desc.fp_callee_saved));

    // 2a. Regalloc on Win64: a leaf Win64 function with 8 simultaneously live FP values
    //     allocates into callee-saved `xmm6..xmm14` and reports them in `used_callee_saved_fp`
    //     so prologue/epilogue saves and restores them for Win64 callers.
    {
        var vf = mach.VFunc.init("win64_xmm_callee_saved_leaf", win64_desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        var fregs: [8]mach.VReg = undefined;
        for (0..8) |i| {
            fregs[i] = try vf.addVReg(gpa, .fp, 8);
            _ = try vf.appendInst(gpa, bb0, 1, &.{
                .{ .vreg = fregs[i], .kind = .def },
            }, .{});
        }
        var acc = fregs[0];
        for (1..8) |i| {
            const next = try vf.addVReg(gpa, .fp, 8);
            _ = try vf.appendInst(gpa, bb0, 2, &.{
                .{ .vreg = next, .kind = .def },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = fregs[i], .kind = .use },
            }, .{});
            acc = next;
        }
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
        }, .{ .flags = .{ .is_terminator = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expect(alloc.used_callee_saved_fp != 0);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp & win64_desc.fp_caller_saved);
    }

    // 2b. Regalloc on Win64 outgoing call: because upstream `CodeGen.zig` fallback Win64
    //     callees do not preserve `xmm6..xmm15`, outgoing calls clobber all `xmm0..xmm15`
    //     (`fp_allocatable | scratch_fp`) so any FP value live across the call is safely spilled.
    {
        var vf = mach.VFunc.init("win64_xmm_live_across_call", win64_desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const f0 = try vf.addVReg(gpa, .fp, 8);
        const f1 = try vf.addVReg(gpa, .fp, 8);
        const g0 = try vf.addVReg(gpa, .gp, 8);
        // Win64 positional params: slot 0 = rcx (idx 3), slot 1 = xmm1 (idx 1)
        _ = try vf.appendInst(gpa, bb0, 0, &.{
            .{ .vreg = g0, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(3) } },
            .{ .vreg = f0, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(1) } },
        }, .{});
        // Outgoing Win64 call conservatively clobbering all XMM0..XMM15 (`auto_call_clobbers_fp`).
        _ = try vf.appendInst(gpa, bb0, 1, &.{
            .{ .vreg = f1, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
            .{ .vreg = g0, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(3) } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = win64_desc.gp_caller_saved | win64_desc.scratch_gp.mask(),
            .clobbers_fp = win64_desc.fp_allocatable | win64_desc.scratch_fp.mask(),
        });
        const fsum = try vf.addVReg(gpa, .fp, 8);
        _ = try vf.appendInst(gpa, bb0, 2, &.{
            .{ .vreg = fsum, .kind = .def },
            .{ .vreg = f0, .kind = .use },
            .{ .vreg = f1, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = fsum, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
        }, .{ .flags = .{ .is_terminator = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expect(alloc.spill_slots.len >= 1);
    }

    // 3. FrameLayout: odd callee-saved GP (1 -> 8B) + 3 callee-saved XMMs (48B) + 32B Win64 shadow space
    //    must place saved XMMs at 16B-aligned negative rbp offsets and reserve >= 32B call stack.
    {
        var f = Func.init("win64_frame", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        f.call_stack_bytes = 32; // mandatory Win64 32B shadow space
        _ = try f.addSlot(gpa, .{ .size = 8192, .alignment = 16 }); // > 4096B stack frame requiring Windows stack probe

        var layout = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2, // rbx (1 GP -> 8B)
            .used_callee_saved_fp = (@as(u64, 1) << 6) | (@as(u64, 1) << 7) | (@as(u64, 1) << 15), // xmm6, xmm7, xmm15
            .has_calls = true,
            .has_avx = false,
            .needs_stack_probe = true,
        });
        defer layout.deinit(gpa);

        try testing.expect(layout.has_frame);
        try testing.expectEqual(@as(u8, 1), layout.saved_gp_count);
        try testing.expectEqual(@as(u8, 3), layout.saved_fp_count);
        // saved_bytes = 8 -> aligned to 16 -> first XMM slot at [rbp - 32], then -48, -64.
        try testing.expectEqual(@as(i32, -32), layout.saved_fp_base_disp);
        try testing.expectEqual(@as(i32, 0), @rem(layout.saved_fp_base_disp, 16));
        try testing.expectEqual(@as(u32, 32), layout.call_stack_aligned);
        // 8192B local slot must NOT fail with error.Unsupported when needs_stack_probe=true.
        try testing.expect(layout.sub_rsp_bytes >= 8192 + 48);
        try testing.expectEqual(@as(u32, 0), (layout.saved_bytes + layout.sub_rsp_bytes) % 16);
    }
}

test "wave P3: mach_licm hoists GP is_hoistable across br_if preheader without hoisting FP/YMM" {
    const gpa = testing.allocator;
    const dummy_target: mach.TargetDesc = .{
        .gp_allocatable = 0x00ff,
        .fp_allocatable = 0xff00,
        .gp_caller_saved = 0x00ff,
        .gp_callee_saved = 0,
        .fp_caller_saved = 0xff00,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(16),
        .scratch_fp = mach.PhysReg.fromIndex(17),
    };

    var vf = mach.VFunc.init("mach_licm_br_if_pre", dummy_target);
    defer vf.deinit(gpa);

    const bb_pre = try vf.addBlock(gpa);
    const bb_loop = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);

    const v_gp_hoist = try vf.addVReg(gpa, .gp, 8);
    const v_fp_hoist = try vf.addVReg(gpa, .fp, 32);
    const v_cond = try vf.addVReg(gpa, .gp, 1);

    // Preheader ends in `br_if` (2 successors: bb_loop and bb_exit)
    _ = try vf.appendInst(gpa, bb_pre, 1, &.{.{ .vreg = v_cond, .kind = .def }}, .{});
    _ = try vf.appendInst(gpa, bb_pre, 2, &.{.{ .vreg = v_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_pre, bb_loop, &.{});
    try vf.addEdge(gpa, bb_pre, bb_exit, &.{});

    // Loop body has one GP is_hoistable (e.g. lea_table_base/sym_addr) and one 32B FP is_hoistable (YMM)
    const gp_iid = try vf.appendInst(gpa, bb_loop, 10, &.{.{ .vreg = v_gp_hoist, .kind = .def }}, .{ .flags = .{ .is_hoistable = true } });
    const fp_iid = try vf.appendInst(gpa, bb_loop, 11, &.{.{ .vreg = v_fp_hoist, .kind = .def }}, .{ .flags = .{ .is_hoistable = true } });
    _ = try vf.appendInst(gpa, bb_loop, 2, &.{.{ .vreg = v_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop, bb_loop, &.{});
    try vf.addEdge(gpa, bb_loop, bb_exit, &.{});

    _ = try vf.appendInst(gpa, bb_exit, 3, &.{}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    const stats = try mach_licm.run(gpa, &vf);
    try testing.expectEqual(@as(u32, 1), stats.insts_hoisted);

    // GP hoistable inst moved to bb_pre; 32B FP/YMM hoistable inst stayed in bb_loop!
    var gp_in_pre = false;
    for (vf.blockConst(bb_pre).insts.items) |iid| {
        if (iid == gp_iid) gp_in_pre = true;
    }
    var fp_in_loop = false;
    for (vf.blockConst(bb_loop).insts.items) |iid| {
        if (iid == fp_iid) fp_in_loop = true;
    }
    try testing.expect(gp_in_pre);
    try testing.expect(fp_in_loop);
}

test "AArch64 Wave A1: isel + regalloc on straight-line ALU, loop, br_table, and calls" {
    const gpa = testing.allocator;

    // 1. Loop with icmp+br_if fusion and immediate add.
    {
        var f = Func.init("a64_sum_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb1, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb1, .i64);
        const acc = try f.addBlockParam(gpa, bb1, .i64);
        const next_acc = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = acc, .b = i } });
        const next_i = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb1, cond, bb1, &.{ next_i, next_acc }, bb2, &.{next_acc});

        const res = try f.addBlockParam(gpa, bb2, .i64);
        _ = try f.addRet(gpa, bb2, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        // Verify x18 was never allocated to any operand.
        for (alloc.operand_regs) |pr| {
            try testing.expect(pr != a64_target.gp.x18);
        }
    }

    // 2. Call with live values across call -> uses callee-saved GP & FP regs, never x18.
    {
        var f = Func.init("a64_call_callee_saved", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .f64);
        const call_res = try f.addCall(gpa, bb0, .i64, .nav, 42, 0, &.{p0});
        const sum_i = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_res, .b = p0 } });
        const sum_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = sum_i } });
        const out_f = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = sum_f, .b = p1 } });
        _ = try f.addRet(gpa, bb0, &.{out_f});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expect(isel_res.has_calls);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // Both `p0` (GP) and `p1` (FP) are live across the call, so RA allocates callee-saved GP & FP regs!
        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expect(alloc.used_callee_saved_fp != 0);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp & a64_target.gp.x18.mask());
    }

    // 3. br_table with single value and range cases.
    {
        var f = Func.init("a64_br_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);

        const v = try f.addBlockParam(gpa, bb0, .i32);
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_a, .args = &.{} },
            .{ .lo = 10, .hi = 20, .target = bb_b, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb0, v, bb_def, &.{}, &cases);

        const ca = try f.addIconst(gpa, bb_a, .i64, 100);
        _ = try f.addRet(gpa, bb_a, &.{ca});
        const cb = try f.addIconst(gpa, bb_b, .i64, 200);
        _ = try f.addRet(gpa, bb_b, &.{cb});
        const cd = try f.addIconst(gpa, bb_def, .i64, 300);
        _ = try f.addRet(gpa, bb_def, &.{cd});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 1), isel_res.br_tables.items.len);
        try testing.expectEqual(@as(usize, 2), isel_res.br_table_cases.items.len);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "AArch64 NEON: v128 regClass/byteSize, vec_loop -> isel + regalloc, and AAPCS64 v8..v15 call-clobber safety" {
    const gpa = testing.allocator;

    // 1. v128 maps to 16-byte .fp; v256 remains unsupported on AArch64 NEON.
    try testing.expectEqual(@as(?mach.RegClass, .fp), a64_isel.scalarRegClass(.v128));
    try testing.expectEqual(@as(?u8, 16), a64_isel.scalarByteSize(.v128));
    try testing.expectEqual(@as(?mach.RegClass, null), a64_isel.scalarRegClass(.v256));
    try testing.expectEqual(@as(?u8, null), a64_isel.scalarByteSize(.v256));

    // 2. End-to-end vec_loop (v128) -> AArch64 isel -> regalloc on integer reduction + float FMA map.
    {
        var f = Func.init("a64_neon_vec_ops", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p_a = try f.addBlockParam(gpa, bb0, .ptr);
        const p_b = try f.addBlockParam(gpa, bb0, .ptr);
        const p_dst = try f.addBlockParam(gpa, bb0, .ptr);
        const s_f = try f.addBlockParam(gpa, bb0, .f32);
        const s_i = try f.addBlockParam(gpa, bb0, .i32);

        const vz = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        const vs_f = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .f32, .a = s_f } });
        const vs_i = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = s_i } });
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_a, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_b, .off = 16, .flags = ir.MemFlags.fromAlign(4) } });
        const vfma = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = va, .b = vs_f, .c = vb } });
        const vmask = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f32, .is_float = true, .cond = @backingInt(ir.FCmpCond.ogt), .a = vfma, .b = vz } });
        const vsel = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .f32, .mask = vmask, .t = vfma, .f = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_dst, .val = vsel, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const vext = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{
            .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = ir.MemFlags.fromAlign(1), .ptr = p_a, .off = 32 },
        });
        const vadd = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = vext, .b = vs_i } });
        const vmm = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smax, .elem = .i32, .a = vadd, .b = vs_i } });
        const vins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .i32, .lane = 2, .vec = vmm, .val = s_i } });
        const lane1 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 1, .a = vins } });
        const red = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = vins } });
        const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = red, .b = lane1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. AAPCS64 upper-64-bit safety: a v128 live across a call MUST be spilled (NOT kept in v8..v15,
    // because AAPCS64 callees only preserve d8..d15 and are free to clobber bits 64..127 of v8..v15).
    {
        var f = Func.init("a64_neon_v128_across_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const c = try f.addCall(gpa, bb0, .i32, .nav, 99, 0, &.{p});
        const r = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = v0 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = r, .b = c } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // Must have a 16-byte spill slot for `v0` across the call and zero bogus d8..d15 saves!
        var has_16b_spill = false;
        for (alloc.spill_slots) |ss| {
            if (ss.size == 16 and ss.alignment == 16) has_16b_spill = true;
        }
        try testing.expect(has_16b_spill);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp);
    }
}

test "AArch64 NEON: full vec_loop -> a64_isel -> regalloc (reduction, saxpy fma, SLP dot, vload_ext + vselect)" {
    const gpa = testing.allocator;
    const neon_cfg: vec_loop.VecConfig = .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
    };

    // 1. Contiguous integer reductions across widths and ops (4x unrolled `v128`).
    const RedSpec = struct { ty: ir.ScalarType, shift: u64, op: ir.Opcode };
    const red_specs = [_]RedSpec{
        .{ .ty = .i8, .shift = 0, .op = .bit_xor },
        .{ .ty = .i16, .shift = 1, .op = .bit_or },
        .{ .ty = .i32, .shift = 2, .op = .add },
        .{ .ty = .i64, .shift = 3, .op = .add },
    };
    for (red_specs) |sp| {
        var f = Func.init("a64_neon_red", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, sp.ty);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const limit = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const init_acc = try f.addIconst(gpa, bb0, sp.ty, 0);
        const csh = if (sp.shift > 0) try f.addIconst(gpa, bb0, .i64, sp.shift) else ir.InstId.none;
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, init_acc });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, sp.ty);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = limit } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = if (sp.shift > 0) try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh } }) else iv;
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, sp.ty, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const acc_next = try f.appendInst(gpa, bb_body, sp.op, sp.ty, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, bb_exit, &.{acc});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. `f32` SAXPY store-map loop with packed FMA (`y[i] = a * x[i] + y[i]`).
    {
        var f = Func.init("a64_neon_saxpy_f32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const x_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const y_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const a_val = try f.addBlockParam(gpa, bb0, .f32);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const px = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_ptr, .b = off } });
        const py = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y_ptr, .b = off } });
        const lx = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = px, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const ly = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = py, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const res = try f.appendInst(gpa, bb_body, .fma, .f32, .{ .fma = .{ .a = a_val, .b = lx, .c = ly } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = py, .val = res, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_vfma = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op)) == .vfma) saw_vfma = true;
        }
        try testing.expect(saw_vfma);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. `f64` SLP 2-lane dot product (`vzero`, `vinsert`, `vfma`, `vextract`).
    {
        var f = Func.init("a64_neon_dot_f64_slp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const csh3 = try f.addIconst(gpa, bb0, .i64, 3);
        const f0 = try f.addFconst(gpa, bb0, .f64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0, f0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const s0 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const s1 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ s0, s1 });

        const sh0 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
        const pa0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
        const pb0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh0 } });
        const la0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p0 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la0, .b = lb0 } });
        const ns0 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = p0 } });

        const iv1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh1 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
        const pa1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
        const pb1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh1 } });
        const la1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p1 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la1, .b = lb1 } });
        const ns1 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = p1 } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, ns0, ns1 });

        const es0 = try f.addBlockParam(gpa, bb_exit, .f64);
        const es1 = try f.addBlockParam(gpa, bb_exit, .f64);
        const total = try f.appendInst(gpa, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
        _ = try f.addRet(gpa, bb_exit, &.{total});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. `i8 -> i32` widened load + `smax` + branchless `vcmp`/`vselect` store-map loop.
    {
        var f = Func.init("a64_neon_widen_select", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const thresh = try f.addIconst(gpa, bb0, .i32, 10);
        const zero32 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const ps = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = iv } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ps, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ext = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const gt = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ext, .b = thresh } });
        const sel = try f.appendInst(gpa, bb_body, .select, .i32, .{ .select = .{ .cond = gt, .t = ext, .f = zero32 } });
        const doff = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const pd = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = doff } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sel, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_vload_ext = false;
        var saw_vcmp = false;
        var saw_vselect = false;
        for (isel_res.vfunc.insts.items) |vi| {
            switch (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op))) {
                .vload_ext => saw_vload_ext = true,
                .vcmp => saw_vcmp = true,
                .vselect => saw_vselect = true,
                else => {},
            }
        }
        try testing.expect(saw_vload_ext);
        try testing.expect(saw_vcmp);
        try testing.expect(saw_vselect);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 3B Rank 1: dead save/restore cancellation, spill-slot reuse, and width/call guards" {
    const gpa = testing.allocator;

    // Tiny synthetic target with 3 allocatable GP regs (r0, r1, r2; scratch r3) and
    // 2 allocatable FP regs (v0, v1; scratch v2) to deterministically trigger spills
    // and emergency live-through save/restores.
    const tiny_target: mach.TargetDesc = .{
        .gp_allocatable = 0b0111,
        .fp_allocatable = 0b0011,
        .gp_caller_saved = 0b0111,
        .gp_callee_saved = 0b0000,
        .fp_caller_saved = 0b0011,
        .fp_callee_saved = 0b0000,
        .scratch_gp = mach.PhysReg.fromIndex(3),
        .scratch_fp = mach.PhysReg.fromIndex(2),
    };
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);

    // 1. Positive (Rank 1A + 1B): Inside a loop with 2 live-through GP regs (`lt0`, `lt1`)
    //    pinned in `r0, r1`, run a sequential chain of 6 short-lived 4-byte local spilled temps
    //    `t0 -> t1 -> t2 -> t3 -> t4 -> t5` (each dead before loop exit).
    //    Verify:
    //    - Rank 1A: ZERO redundant back-to-back `load_spill(r, s)` -> `store_spill(r, s)`
    //      save/restore thrashing pairs remain, and ZERO dead `load_spill(r, s)` immediately
    //      overwritten by another `load_spill(r, s2)` without an intervening read!
    //    - Rank 1B: The 6 non-overlapping local 4-byte spilled temps reuse stack slots
    //      (<= 3 4-byte spill slots total, instead of 6 separate slots!).
    {
        var vf = mach.VFunc.init("rank1_chacha_thrash_and_reuse", tiny_target);
        defer vf.deinit(gpa);

        const b_entry = try vf.addBlock(gpa);
        const b_loop = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(b_loop).loop_depth = 1;

        const lt0 = try vf.addVReg(gpa, .gp, 8);
        const lt1 = try vf.addVReg(gpa, .gp, 8);
        const lt2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, b_entry, 1, &.{
            .{ .vreg = lt0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = lt1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = lt2, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, b_entry, 99, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, b_entry, b_loop, &.{});

        // Pin `lt0, lt1, lt2` with high use density inside `b_loop` (2 uses per inst) so they
        // stay in `r0, r1, r2`, forcing `t0..t5` to spill and triggering emergency save/restore.
        for (0..16) |_| {
            _ = try vf.appendInst(gpa, b_loop, 5, &.{
                .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
                .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
                .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
            }, .{});
        }
        const seed = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, b_loop, 6, &.{
            .{ .vreg = seed, .kind = .def },
        }, .{});
        var prev = seed;
        var last_t = seed;
        for (0..6) |step| {
            const nxt = try vf.addVReg(gpa, .gp, 4);
            _ = try vf.appendInst(gpa, b_loop, @intCast(10 + step), &.{
                .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = prev, .kind = .use },
            }, .{});
            prev = nxt;
            last_t = nxt;
        }
        // Consume `last_t` in a normal instruction (not the terminator!) so `lt0..lt2` can all
        // stay live in `r0, r1, r2` across the entire loop without needing 4 regs at the terminator!
        _ = try vf.appendInst(gpa, b_loop, 20, &.{
            .{ .vreg = last_t, .kind = .use },
            .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{});
        _ = try vf.appendInst(gpa, b_loop, 21, &.{
            .{ .vreg = lt0, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, b_loop, b_loop, &.{});
        try vf.addEdge(gpa, b_loop, b_exit, &.{});

        _ = try vf.appendInst(gpa, b_exit, 30, &.{
            .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
            .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Confirm `lt0..lt2` stayed in regs (so `t0..t5` truly spilled and forced save/restores).
        try testing.expect(alloc.vreg_homes[lt0.index()] == .reg);
        try testing.expect(alloc.vreg_homes[lt1.index()] == .reg);
        try testing.expect(alloc.vreg_homes[lt2.index()] == .reg);
        try testing.expect(alloc.vreg_homes[last_t.index()] == .spill);

        // Rank 1B: count 4-byte spill slots — 6 sequential local temps must pack into <= 3 slots!
        var slots_4b: usize = 0;
        for (alloc.spill_slots) |si| {
            if (si.size == 4) slots_4b += 1;
        }
        try testing.expect(slots_4b > 0 and slots_4b <= 3);

        // Rank 1A: inspect the flattened edit stream across consecutive instructions in `b_loop`.
        // There must be NO `load_spill(r, s)` immediately followed (with no intervening inst) by
        // `store_spill(r, s)` or immediately overwritten by another `load_spill(r, s2)`!
        const loop_insts = vf.blockConst(b_loop).insts.items;
        for (0..loop_insts.len - 1) |k| {
            const after_k = alloc.afterInstEdits(loop_insts[k]);
            const before_next = alloc.beforeInstEdits(loop_insts[k + 1]);
            // Check every `load_spill` in `after_k` against edits in `before_next` before `inst[k+1]`.
            for (after_k, 0..) |ed_a, ai| {
                if (ed_a != .load_spill) continue;
                const la = ed_a.load_spill;
                // Check if read by any remaining edit in `after_k`.
                var read_in_after = false;
                for (after_k[ai + 1 ..]) |ed_a2| {
                    switch (ed_a2) {
                        .store_spill => |s| if (s.class == la.class and s.src == la.dst) {
                            read_in_after = true;
                        },
                        .move_reg => |m| if (m.class == la.class and m.src == la.dst) {
                            read_in_after = true;
                        },
                        else => {},
                    }
                }
                if (read_in_after) continue;
                for (before_next) |ed_b| {
                    switch (ed_b) {
                        .store_spill => |sb| {
                            // Must NOT redundantly store the exact `(class, reg, slot, size)` just loaded!
                            if (sb.class == la.class and sb.src == la.dst and sb.slot == la.slot and sb.byte_size == la.byte_size) {
                                return error.TestUnexpectedResult;
                            }
                            if (sb.class == la.class and sb.src == la.dst) break;
                        },
                        .load_spill => |lb| {
                            if (lb.class == la.class and lb.dst == la.dst and !lb.foldable) {
                                // Unfoldable overwrite of `la.dst` with no intervening read means `la` was dead!
                                return error.TestUnexpectedResult;
                            }
                            if (lb.class == la.class and lb.dst == la.dst) break;
                        },
                        .move_reg => |mb| {
                            if (mb.class == la.class and mb.src == la.dst) break;
                            if (mb.class == la.class and mb.dst == la.dst) break;
                        },
                        .remat => |rb| {
                            if (rb.class == la.class and rb.dst == la.dst) break;
                        },
                    }
                }
            }
        }
    }

    // 2. Negative (Rank 1B): Loop-carried spilled value `lc` MUST NEVER share a spill slot
    //    with a local spilled temp `loc` inside the loop body!
    {
        var vf = mach.VFunc.init("rank1b_loop_carried_no_alias", tiny_target);
        defer vf.deinit(gpa);

        const b_entry = try vf.addBlock(gpa);
        const b_loop = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(b_loop).loop_depth = 1;

        const lt0 = try vf.addVReg(gpa, .gp, 8);
        const lt1 = try vf.addVReg(gpa, .gp, 8);
        const lt2 = try vf.addVReg(gpa, .gp, 8);
        const lc = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, b_entry, 1, &.{
            .{ .vreg = lt0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = lt1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = lt2, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, b_entry, 2, &.{
            .{ .vreg = lc, .kind = .def },
        }, .{});
        _ = try vf.appendInst(gpa, b_entry, 99, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, b_entry, b_loop, &.{});

        for (0..16) |_| {
            _ = try vf.appendInst(gpa, b_loop, 5, &.{
                .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
                .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
                .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
            }, .{});
        }
        const loc = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, b_loop, 10, &.{
            .{ .vreg = loc, .kind = .def },
            .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{});
        const loc2 = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, b_loop, 11, &.{
            .{ .vreg = loc2, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = loc, .kind = .use },
            .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{});
        _ = try vf.appendInst(gpa, b_loop, 12, &.{
            .{ .vreg = loc2, .kind = .use },
            .{ .vreg = lt2, .kind = .use, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, b_loop, 13, &.{
            .{ .vreg = lt0, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, b_loop, b_loop, &.{});
        try vf.addEdge(gpa, b_loop, b_exit, &.{});

        // `lc` is used in `b_exit` so it is live across the entire loop!
        _ = try vf.appendInst(gpa, b_exit, 30, &.{
            .{ .vreg = lc, .kind = .use },
            .{ .vreg = lt0, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = lt1, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        const lc_home = alloc.vreg_homes[lc.index()];
        const loc_home = alloc.vreg_homes[loc.index()];
        try testing.expect(lc_home == .spill and loc_home == .spill);
        try testing.expect(lc_home.spill != loc_home.spill);
    }

    // 3. Negative (Rank 1A): Partial 1-byte GP def on `r0` MUST NOT kill a preceding 8-byte
    //    `load_spill` into `r0`, and a call reading `r0` MUST NOT allow `load_spill` into `r0`
    //    to be killed!
    {
        var vf = mach.VFunc.init("rank1a_partial_and_call_guards", tiny_target);
        defer vf.deinit(gpa);

        const b0 = try vf.addBlock(gpa);
        const v0 = try vf.addVReg(gpa, .gp, 8);
        const v1 = try vf.addVReg(gpa, .gp, 8);
        const v2 = try vf.addVReg(gpa, .gp, 8);
        const sp = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, b0, 1, &.{
            .{ .vreg = v0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = v1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = v2, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, b0, 10, &.{
            .{ .vreg = sp, .kind = .def },
        }, .{});
        // Intervening uses of `v0, v1, v2` keep all 3 regs occupied so `sp` MUST spill!
        for (0..4) |_| {
            _ = try vf.appendInst(gpa, b0, 11, &.{
                .{ .vreg = v0, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = v1, .kind = .use, .constraint = .{ .fixed = r1 } },
                .{ .vreg = v2, .kind = .use, .constraint = .{ .fixed = r2 } },
            }, .{});
        }
        // Call reading `sp` in `r0` (and clobbering `r0`); `v0..v2` are live-through across the call!
        const call_iid = try vf.appendInst(gpa, b0, 2, &.{
            .{ .vreg = sp, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_call = true }, .clobbers_gp = r0.mask() });
        // Partial 1-byte def on `r0` (does NOT overwrite upper 56 bits of `r0`!)
        const p1 = try vf.addVReg(gpa, .gp, 1);
        _ = try vf.appendInst(gpa, b0, 3, &.{
            .{ .vreg = p1, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        _ = try vf.appendInst(gpa, b0, 4, &.{
            .{ .vreg = v0, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = v1, .kind = .use, .constraint = .{ .fixed = r1 } },
            .{ .vreg = v2, .kind = .use, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, b0, 5, &.{
            .{ .vreg = p1, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // `sp` must have spilled, and `before_inst[call_iid]` MUST still reload `sp` into `r0`!
        try testing.expect(alloc.vreg_homes[sp.index()] == .spill);
        var saw_call_arg_r0 = false;
        for (alloc.beforeInstEdits(call_iid)) |ed| {
            if (ed == .load_spill and ed.load_spill.dst == r0) saw_call_arg_r0 = true;
        }
        try testing.expect(saw_call_arg_r0);
    }
}

test "Phase 3C Rank 6A: regalloc backward dead store_spill elimination (positive and negative)" {
    const gpa = testing.allocator;

    // Tiny 2-GP target so spilling is deterministic: r0, r1 allocatable; r2 scratch.
    const tiny_target: mach.TargetDesc = .{
        .gp_allocatable = 0b0011,
        .fp_allocatable = 0b0001,
        .gp_caller_saved = 0b0011,
        .gp_callee_saved = 0,
        .fp_caller_saved = 0b0001,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(2),
        .scratch_fp = mach.PhysReg.fromIndex(1),
    };

    // Directly test `regalloc.eliminateDeadBlockSpillStores` via a synthetic `VFunc` with
    // back-to-back spilled updates where forward cache removes the intermediate reload,
    // leaving a dead `store_spill` immediately overwritten by the next `store_spill` to the same slot!
    {
        var vf = mach.VFunc.init("rank6a_dead_store_spill", tiny_target);
        defer vf.deinit(gpa);
        const b0 = try vf.addBlock(gpa);
        const v_a = try vf.addVReg(gpa, .gp, 4);
        const v_b = try vf.addVReg(gpa, .gp, 4);
        const v_c = try vf.addVReg(gpa, .gp, 4);
        const v_d = try vf.addVReg(gpa, .gp, 4);

        // Define 4 simultaneously live vregs on a 2-reg target -> forces spills.
        _ = try vf.appendInst(gpa, b0, 1, &.{.{ .vreg = v_a, .kind = .def }}, .{});
        _ = try vf.appendInst(gpa, b0, 2, &.{.{ .vreg = v_b, .kind = .def }}, .{});
        _ = try vf.appendInst(gpa, b0, 3, &.{.{ .vreg = v_c, .kind = .def }}, .{});
        _ = try vf.appendInst(gpa, b0, 4, &.{.{ .vreg = v_d, .kind = .def }}, .{});

        // Two sequential in-place transforms on v_d -> v_d1 -> v_d2 while v_a, v_b, v_c stay live!
        const v_d1 = try vf.addVReg(gpa, .gp, 4);
        const v_d2 = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, b0, 5, &.{
            .{ .vreg = v_d1, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_d, .kind = .use },
            .{ .vreg = v_a, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, b0, 6, &.{
            .{ .vreg = v_d2, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_d1, .kind = .use },
        }, .{});
        // Keep v_a, v_b, v_c, v_d2 live to exit.
        const v_out = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, b0, 7, &.{
            .{ .vreg = v_out, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_b, .kind = .use },
            .{ .vreg = v_c, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, b0, 8, &.{
            .{ .vreg = v_out, .kind = .use },
            .{ .vreg = v_d2, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        // Verify `num_home_slots` is populated and no adjacent duplicate `store_spill` to the
        // exact same slot without an intervening `load_spill` survives in `b0`.
        try testing.expect(res.num_home_slots <= res.spill_slots.len);
        const blk = vf.blockConst(b0);
        var last_unseen_store = try gpa.alloc(bool, res.spill_slots.len);
        defer gpa.free(last_unseen_store);
        @memset(last_unseen_store, false);
        for (blk.insts.items) |iid| {
            for (res.beforeInstEdits(iid)) |ed| {
                switch (ed) {
                    .load_spill => |l| last_unseen_store[l.slot.index()] = false,
                    .store_spill => |s| {
                        // A second store to the same slot with zero intervening load is dead!
                        try testing.expect(!last_unseen_store[s.slot.index()]);
                        last_unseen_store[s.slot.index()] = true;
                    },
                    else => {},
                }
            }
            for (res.afterInstEdits(iid)) |ed| {
                switch (ed) {
                    .load_spill => |l| last_unseen_store[l.slot.index()] = false,
                    .store_spill => |s| {
                        try testing.expect(!last_unseen_store[s.slot.index()]);
                        last_unseen_store[s.slot.index()] = true;
                    },
                    else => {},
                }
            }
        }
    }
}

test "Phase 3C Rank 9: regalloc avoids stealing pending affinity-group reg across sibling inner loops" {
    const gpa = testing.allocator;

    // 3 allocatable GP regs (r0, r1 caller-saved; r2 callee-saved; r3 scratch).
    // Outer loop `b_hdr(h_outer, cond_live)` dispatches to:
    //   - inner loop 1 `b_inner1(h_in1)`: updates `h_in1` and returns it to `h_outer`
    //   - sibling inner loop 2 `b_inner2(num_acc)`: unrelated hot acc while `h_outer` is live-through!
    // `h_outer` and `h_in1` MUST coalesce into the same register (0 entry/exit moves for `b_inner1`),
    // while `num_acc` takes a different register instead of stealing `h_in1`'s register!
    const target: mach.TargetDesc = .{
        .gp_allocatable = 0b0111,
        .fp_allocatable = 0b0001,
        .gp_caller_saved = 0b0011,
        .gp_callee_saved = 0b0100,
        .fp_caller_saved = 0b0001,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(3),
        .scratch_fp = mach.PhysReg.fromIndex(1),
    };

    var vf = mach.VFunc.init("rank9_nested_loop_aff", target);
    defer vf.deinit(gpa);

    const b_entry = try vf.addBlock(gpa);
    const b_hdr = try vf.addBlock(gpa);
    vf.blocks.items[b_hdr.index()].loop_depth = 1;
    const b_inner1 = try vf.addBlock(gpa);
    vf.blocks.items[b_inner1.index()].loop_depth = 2;
    const b_inner2 = try vf.addBlock(gpa);
    vf.blocks.items[b_inner2.index()].loop_depth = 2;
    const b_after2 = try vf.addBlock(gpa);
    vf.blocks.items[b_after2.index()].loop_depth = 1;
    const b_exit = try vf.addBlock(gpa);

    const v_h0 = try vf.addVReg(gpa, .gp, 8);
    const v_k = try vf.addVReg(gpa, .gp, 8);
    const v_h_in1_n = try vf.addVReg(gpa, .gp, 8);
    const v_num_n = try vf.addVReg(gpa, .gp, 8);
    const v_h_after2 = try vf.addVReg(gpa, .gp, 8);

    // b_entry: def v_h0, v_k -> b_hdr(v_h0)
    _ = try vf.appendInst(gpa, b_entry, 1, &.{.{ .vreg = v_h0, .kind = .def }}, .{});
    _ = try vf.appendInst(gpa, b_entry, 2, &.{.{ .vreg = v_k, .kind = .def }}, .{});
    _ = try vf.appendInst(gpa, b_entry, 10, &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, b_entry, b_hdr, &.{v_h0});

    // b_hdr(v_h_outer): branches to b_inner1(v_h_outer), b_inner2(v_k), or b_exit
    const v_h_outer = try vf.addBlockParam(gpa, b_hdr, .gp, 8);
    _ = try vf.appendInst(gpa, b_hdr, 11, &.{.{ .vreg = v_k, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, b_hdr, b_inner1, &.{v_h_outer});
    try vf.addEdge(gpa, b_hdr, b_inner2, &.{v_k});
    try vf.addEdge(gpa, b_hdr, b_exit, &.{});

    // b_inner1(v_h_in1): hot inner loop updating h_in1 tied, exits back to b_hdr(v_h_in1_n)
    const v_h_in1 = try vf.addBlockParam(gpa, b_inner1, .gp, 8);
    _ = try vf.appendInst(gpa, b_inner1, 20, &.{
        .{ .vreg = v_h_in1_n, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_h_in1, .kind = .use },
        .{ .vreg = v_k, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, b_inner1, 11, &.{.{ .vreg = v_h_in1_n, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, b_inner1, b_inner1, &.{v_h_in1_n});
    try vf.addEdge(gpa, b_inner1, b_hdr, &.{v_h_in1_n});

    // b_inner2(v_num): hot sibling inner loop while v_h_outer is live-through!
    const v_num = try vf.addBlockParam(gpa, b_inner2, .gp, 8);
    _ = try vf.appendInst(gpa, b_inner2, 21, &.{
        .{ .vreg = v_num_n, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_num, .kind = .use },
        .{ .vreg = v_k, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, b_inner2, 11, &.{.{ .vreg = v_num_n, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, b_inner2, b_inner2, &.{v_num_n});
    try vf.addEdge(gpa, b_inner2, b_after2, &.{v_num_n});

    // b_after2(v_num_out): mixes v_num_out into v_h_outer and returns to b_hdr
    const v_num_out = try vf.addBlockParam(gpa, b_after2, .gp, 8);
    _ = try vf.appendInst(gpa, b_after2, 22, &.{
        .{ .vreg = v_h_after2, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_h_outer, .kind = .use },
        .{ .vreg = v_num_out, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, b_after2, 10, &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, b_after2, b_hdr, &.{v_h_after2});

    // b_exit: ret v_h_outer
    _ = try vf.appendInst(gpa, b_exit, 30, &.{.{ .vreg = v_h_outer, .kind = .use }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var res = try regalloc.allocate(gpa, &vf);
    defer res.deinit(gpa);

    // `v_h_outer` and `v_h_in1` MUST share the exact same physical register!
    try testing.expect(res.vreg_homes[v_h_outer.index()] == .reg);
    try testing.expect(res.vreg_homes[v_h_outer.index()].eql(res.vreg_homes[v_h_in1.index()]));
}

test "Phase 4B Rank 2: backedge affinity consistency and spill-slot coalescing (pos & neg)" {
    const gpa = testing.allocator;

    // 1. Positive: 4 allocatable GP regs with 6 loop-carried state variables (`s0..s5`),
    //    where `s_in` and `s_out` have deliberately skewed live lengths & exit uses (mimicking
    //    ChaCha20 / BLAKE3). Every chain MUST either keep the SAME physical register across the
    //    backedge OR coalesce into the SAME spill slot -> ZERO backedge parallel-copy edits!
    {
        const tiny_target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_1111, // r0..r3
            .fp_allocatable = 0b0000_0001, // f0
            .gp_caller_saved = 0b0000_1111,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(4),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("rank2_backedge_coalesce", tiny_target);
        defer vf.deinit(gpa);

        const bb_pre = try vf.addBlock(gpa);
        const bb_loop = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_loop).loop_depth = 1;

        var inits: [6]mach.VReg = undefined;
        var params: [6]mach.VReg = undefined;
        var outs: [6]mach.VReg = undefined;
        for (0..6) |i| {
            inits[i] = try vf.addBlockParam(gpa, bb_pre, .gp, 4);
            params[i] = try vf.addBlockParam(gpa, bb_loop, .gp, 4);
            outs[i] = try vf.addVReg(gpa, .gp, 4);
        }
        _ = try vf.appendInst(gpa, bb_pre, 10, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_pre, bb_loop, &inits);

        // Update state words in skewed order (so earlier params have short `in` / long `out`,
        // while later params have long `in` / short `out`) using 2-address tied ops!
        // Use `outs[0]` at `i == 5` (like ChaCha20/BLAKE3 quarter-rounds) so all 6 chains
        // are genuinely non-overlapping across `params[i] -> outs[i]`.
        for (0..6) |i| {
            const partner = if (i + 1 < 6) params[i + 1] else outs[0];
            _ = try vf.appendInst(gpa, bb_loop, 20, &.{
                .{ .vreg = outs[i], .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = params[i], .kind = .use },
                .{ .vreg = partner, .kind = .use },
            }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        }
        // Conditional branch back to `bb_loop` or out to `bb_exit`.
        _ = try vf.appendInst(gpa, bb_loop, 30, &.{
            .{ .vreg = outs[0], .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop, bb_loop, &outs);
        try vf.addEdge(gpa, bb_loop, bb_exit, &.{});

        // Give `outs[4]` and `outs[5]` extra uses in `bb_exit` (skewing `prio_weight` vs `params`).
        const ret_v = try vf.addVReg(gpa, .gp, 4);
        _ = try vf.appendInst(gpa, bb_exit, 20, &.{
            .{ .vreg = ret_v, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = outs[4], .kind = .use },
            .{ .vreg = outs[5], .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_exit, 40, &.{
            .{ .vreg = ret_v, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        // Locate the backedge (critical edge `bb_loop -> tramp -> bb_loop`).
        const tramp_bid = vf.blockConst(bb_loop).succs.items[0].target;
        try testing.expectEqual(bb_loop, vf.blockConst(tramp_bid).succs.items[0].target);

        // Every single loop-carried chain MUST have identical home across the backedge ->
        // ZERO backedge parallel-copy edits!
        try testing.expectEqual(@as(usize, 0), res.edgeEdits(tramp_bid, 0).len);
    }

    // 2. Negative soundness test: overlapping loop-carried intervals (`s_old` is STILL used
    //    AFTER `s_new` is defined!) MUST NOT coalesce into the same spill slot!
    {
        const tiny_target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0011, // only r0, r1
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("rank2_overlap_no_coalesce", tiny_target);
        defer vf.deinit(gpa);

        const bb_pre = try vf.addBlock(gpa);
        const bb_loop = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_loop).loop_depth = 1;

        // 2 hot pinned loop-carried vars occupy r0, r1; 3rd var (`s_old` -> `s_new`) MUST spill!
        const a0 = try vf.addBlockParam(gpa, bb_pre, .gp, 4);
        const b0 = try vf.addBlockParam(gpa, bb_pre, .gp, 4);
        const s0 = try vf.addBlockParam(gpa, bb_pre, .gp, 4);

        const a_in = try vf.addBlockParam(gpa, bb_loop, .gp, 4);
        const b_in = try vf.addBlockParam(gpa, bb_loop, .gp, 4);
        const s_old = try vf.addBlockParam(gpa, bb_loop, .gp, 4);
        const s_new = try vf.addVReg(gpa, .gp, 4);
        const a_out = try vf.addVReg(gpa, .gp, 4);
        const b_out = try vf.addVReg(gpa, .gp, 4);

        _ = try vf.appendInst(gpa, bb_pre, 10, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_pre, bb_loop, &.{ a0, b0, s0 });

        // Define `s_new` using `a_in`, while `s_old` is STILL LIVE below!
        _ = try vf.appendInst(gpa, bb_loop, 20, &.{
            .{ .vreg = s_new, .kind = .def },
            .{ .vreg = a_in, .kind = .use },
        }, .{});
        // Heavy uses of `a_in` and `b_in` so they claim `r0` and `r1`, AND read `s_old` AFTER `s_new` is defined!
        _ = try vf.appendInst(gpa, bb_loop, 20, &.{
            .{ .vreg = a_out, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = a_in, .kind = .use },
            .{ .vreg = s_old, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_loop, 20, &.{
            .{ .vreg = b_out, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = b_in, .kind = .use },
            .{ .vreg = s_new, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_loop, 30, &.{
            .{ .vreg = a_out, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop, bb_loop, &.{ a_out, b_out, s_new });
        try vf.addEdge(gpa, bb_loop, bb_exit, &.{});

        _ = try vf.appendInst(gpa, bb_exit, 40, &.{
            .{ .vreg = b_out, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        // `s_old` and `s_new` overlap in `bb_loop`, so their homes MUST NOT be equal!
        const h_old = res.vreg_homes[s_old.index()];
        const h_new = res.vreg_homes[s_new.index()];
        try testing.expect(!h_old.eql(h_new));
    }
}

test "Phase 4B Rank 3: scratch_gp fallback in legalizeInst (pos & neg), parallel-copy scratch src, and reload-cache-aware temp selection" {
    const gpa = testing.allocator;

    // 1. Part 3A Positive vs Negative: 2 allocatable GP regs (`r0`, `r1`), both live-through
    //    across an instruction reading a spilled 3rd value (`v2`):
    //    - `allow_scratch_gp_temp = true`: uses `r2` (`scratch_gp`) with ZERO emergency save/restore!
    //    - `allow_scratch_gp_temp = false`: MUST NOT use `r2` (`scratch_gp`) and MUST save/restore!
    inline for (.{ true, false }) |allow_scr| {
        const tiny_target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0011, // r0, r1
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("rank3_scratch_fallback", tiny_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const v0 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const v1 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const v2 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const v3 = try vf.addVReg(gpa, .gp, 8);

        // Make `v0` and `v1` heavier so `v2` is the spilled one while `v0` & `v1` are live-through.
        const use_iid = try vf.appendInst(gpa, bb0, 20, &.{
            .{ .vreg = v3, .kind = .def },
            .{ .vreg = v2, .kind = .use },
        }, .{ .flags = .{ .allow_scratch_gp_temp = allow_scr } });
        // Keep `v0` and `v1` heavily used after `use_iid`.
        const sum0 = try vf.addVReg(gpa, .gp, 8);
        const sum1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, 21, &.{
            .{ .vreg = sum0, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v0, .kind = .use },
            .{ .vreg = v1, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, 21, &.{
            .{ .vreg = sum1, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = sum0, .kind = .use },
            .{ .vreg = v3, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, 21, &.{
            .{ .vreg = sum1, .kind = .use },
            .{ .vreg = v0, .kind = .use },
            .{ .vreg = v1, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        const op_range = vf.insts.items[use_iid.index()].operands;
        const regs = res.operand_regs[op_range.start .. op_range.start + op_range.len];
        const used_scratch = (regs[0] == tiny_target.scratch_gp or regs[1] == tiny_target.scratch_gp);
        var has_emergency_save = false;
        for (res.beforeInstEdits(use_iid)) |ed| {
            if (ed == .store_spill) has_emergency_save = true;
        }
        if (allow_scr) {
            try testing.expect(used_scratch);
            // Zero emergency save/restore on `use_iid` when `r2` handles the spilled operand!
            try testing.expect(!has_emergency_save);
        } else {
            try testing.expect(!used_scratch);
            // Must have emitted an emergency save/restore of a live-through reg!
            try testing.expect(has_emergency_save);
        }
    }

    // 2. Part 3A Soundness: `resolveParallelCopies` MUST read `src = .reg(scratch)` BEFORE
    //    emitting any `spill <- spill` copy that internally clobbers `scratch`!
    {
        const tiny_target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0011,
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendSlice(gpa, &.{
            .{ .size = 8, .alignment = 8 },
            .{ .size = 8, .alignment = 8 },
            .{ .size = 8, .alignment = 8 },
        });
        var cycle_tmp: mach.SpillSlot = .none;
        var out_edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer out_edits.deinit(gpa);

        const copies = [_]regalloc.ParallelCopy{
            // Placed FIRST deliberately: would clobber scratch_gp if emitted before copy 1!
            .{ .class = .gp, .dst = .{ .spill = mach.SpillSlot.fromIndex(0) }, .src = .{ .spill = mach.SpillSlot.fromIndex(1) }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = mach.SpillSlot.fromIndex(2) }, .src = .{ .reg = tiny_target.scratch_gp }, .byte_size = 8 },
        };
        try regalloc.resolveParallelCopies(gpa, tiny_target, &copies, &slots, &cycle_tmp, &out_edits);

        // The very first edit MUST store `scratch_gp` into slot 2 BEFORE `load_spill(scratch_gp, slot 1)`!
        try testing.expect(out_edits.items.len >= 3);
        try testing.expect(out_edits.items[0] == .store_spill);
        try testing.expectEqual(mach.SpillSlot.fromIndex(2), out_edits.items[0].store_spill.slot);
        try testing.expectEqual(tiny_target.scratch_gp, out_edits.items[0].store_spill.src);
    }

    // 3. Part 3B: Reload-cache-aware temp selection keeps spilled `out_ptr` in one free reg
    //    across intervening spilled-operand instructions so `out_ptr` is reloaded ONLY ONCE!
    //    (Single block so `out_ptr` stays spilled throughout while `h2, h3` die mid-block,
    //    freeing 2 regs `r2, r3` for the alternating `out_ptr` / `x0` / `x1` epilogue stores.)
    {
        const target4: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_1111, // r0..r3
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_1111,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(4),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("rank3b_reload_cache_hint", target4);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const out_ptr = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const x0 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const x1 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const h0 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const h1 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const h2 = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const h3 = try vf.addBlockParam(gpa, bb0, .gp, 8);

        // Give `h0..h3` heavy use weight so they claim `r0..r3` and force `out_ptr`, `x0`, `x1` to spill!
        for (0..4) |_| {
            _ = try vf.appendInst(gpa, bb0, 52, &.{ .{ .vreg = h0, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});
            _ = try vf.appendInst(gpa, bb0, 52, &.{ .{ .vreg = h2, .kind = .use }, .{ .vreg = h3, .kind = .use } }, .{});
        }
        // `h2` and `h3` are now dead, leaving 2 free regs while `h0` & `h1` remain live-through.
        // Naive `@ctz` would clobber `out_ptr`'s temp reg on `x0`/`x1` (3 reloads of `out_ptr`);
        // reload-cache-aware selection keeps `out_ptr` cached -> ONLY 1 reload!
        _ = try vf.appendInst(gpa, bb0, 50, &.{ .{ .vreg = out_ptr, .kind = .use }, .{ .vreg = h0, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 51, &.{ .{ .vreg = x0, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 50, &.{ .{ .vreg = out_ptr, .kind = .use }, .{ .vreg = h0, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 51, &.{ .{ .vreg = x1, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 50, &.{ .{ .vreg = out_ptr, .kind = .use }, .{ .vreg = h0, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, 40, &.{ .{ .vreg = h0, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        const out_home = res.vreg_homes[out_ptr.index()];
        try testing.expect(out_home == .spill);
        const out_slot = out_home.spill;

        var out_reloads: usize = 0;
        for (vf.blockConst(bb0).insts.items) |iid| {
            for (res.beforeInstEdits(iid)) |ed| {
                if (ed == .load_spill and ed.load_spill.slot == out_slot) out_reloads += 1;
            }
        }
        // `out_ptr` MUST be loaded from `out_slot` ONLY ONCE across all 3 stores in `bb0`!
        try testing.expectEqual(@as(usize, 1), out_reloads);
    }

    // 4. Part 3A+Cache: When two consecutive `allow_scratch_gp_temp` instructions both operate
    //    on the same spilled value via `scratch_gp` under full GP pressure (`xor; rorx`),
    //    `runForwardSpillCachePass` caches `scratch_gp` across the scratch-safe boundary
    //    (eliminating the 2nd reload and intermediate dead store!), while an intervening
    //    `allow_scratch_gp_temp = false` instruction MUST invalidate `scratch_gp`!
    inline for (.{ true, false }) |mid_scratch_safe| {
        const tiny_target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0011, // r0, r1
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("rank3_scratch_cache_chain", tiny_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const h0 = try vf.addBlockParam(gpa, bb0, .gp, 4);
        const h1 = try vf.addBlockParam(gpa, bb0, .gp, 4);
        const s0 = try vf.addBlockParam(gpa, bb0, .gp, 4);

        // Make `h0`, `h1` heavy so they claim `r0`, `r1` and `s0 -> s1 -> s2` spill to one slot!
        const s1 = try vf.addVReg(gpa, .gp, 4);
        const s2 = try vf.addVReg(gpa, .gp, 4);
        const i_xor = try vf.appendInst(gpa, bb0, 20, &.{
            .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = s0, .kind = .use },
            .{ .vreg = h0, .kind = .use },
        }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        // Optional intervening instruction that either preserves or clobbers `scratch_gp`.
        _ = try vf.appendInst(gpa, bb0, 22, &.{
            .{ .vreg = h0, .kind = .use },
            .{ .vreg = h1, .kind = .use },
        }, .{ .flags = .{ .allow_scratch_gp_temp = mid_scratch_safe } });
        const i_ror = try vf.appendInst(gpa, bb0, 21, &.{
            .{ .vreg = s2, .kind = .def },
            .{ .vreg = s1, .kind = .use },
        }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        for (0..3) |_| {
            _ = try vf.appendInst(gpa, bb0, 22, &.{ .{ .vreg = h0, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});
        }
        _ = try vf.appendInst(gpa, bb0, 40, &.{
            .{ .vreg = s2, .kind = .use },
            .{ .vreg = h0, .kind = .use },
            .{ .vreg = h1, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        try testing.expect(res.vreg_homes[s0.index()] == .spill);
        try testing.expect(res.vreg_homes[s1.index()] == .spill);
        const ror_before = res.beforeInstEdits(i_ror);
        var ror_reloads_s1 = false;
        for (ror_before) |ed| {
            if (ed == .load_spill and ed.load_spill.slot == res.vreg_homes[s1.index()].spill) {
                ror_reloads_s1 = true;
            }
        }
        const xor_after = res.afterInstEdits(i_xor);
        if (mid_scratch_safe) {
            // `r2` (`scratch_gp`) stayed live across the safe mid inst -> 0 reload before `i_ror`!
            try testing.expect(!ror_reloads_s1);
            // If `s1` and `s2` coalesced to the same slot, `i_xor`'s intermediate store is also dead!
            if (res.vreg_homes[s2.index()] == .spill and
                res.vreg_homes[s2.index()].spill == res.vreg_homes[s1.index()].spill)
            {
                try testing.expectEqual(@as(usize, 0), xor_after.len);
            }
        } else {
            // Unsafe mid inst invalidated `scratch_gp` -> MUST reload `s1` before `i_ror`!
            try testing.expect(ror_reloads_s1);
        }
    }
}

test "Phase 4B R1 Defect 2: resolveParallelCopies preserves live multi-width scratch across cycles and spill swaps" {
    const gpa = testing.allocator;

    const target: mach.TargetDesc = .{
        .gp_allocatable = 0b0000_0011, // r0, r1
        .fp_allocatable = 0b0000_0001,
        .gp_caller_saved = 0b0000_0011,
        .gp_callee_saved = 0,
        .fp_caller_saved = 0b0000_0001,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(2), // r2 (acts as x86 r10)
        .scratch_fp = mach.PhysReg.fromIndex(1),
    };
    const r0 = mach.PhysReg.fromIndex(0);
    const scr = target.scratch_gp;

    // Tiny faithful x86_64/AArch64 edit interpreter: 4B GP loads/moves zero-extend to 64b,
    // 4B GP stores write low 32 bits (truncating upper 32 bits if a caller mistakenly saved an
    // 8B register at 4B width!).
    const Sim = struct {
        fn run(
            edits: []const regalloc.Edit,
            regs_in: [4]u64,
            slots_in: [8]u64,
        ) struct { regs: [4]u64, slots: [8]u64 } {
            var regs = regs_in;
            var slots = slots_in;
            for (edits) |ed| {
                switch (ed) {
                    .move_reg => |m| {
                        const mask: u64 = if (m.byte_size == 4) 0xffff_ffff else std.math.maxInt(u64);
                        regs[m.dst.index()] = regs[m.src.index()] & mask;
                    },
                    .load_spill => |l| {
                        const mask: u64 = if (l.byte_size == 4) 0xffff_ffff else std.math.maxInt(u64);
                        regs[l.dst.index()] = slots[l.slot.index()] & mask;
                    },
                    .store_spill => |s| {
                        const mask: u64 = if (s.byte_size == 4) 0xffff_ffff else std.math.maxInt(u64);
                        slots[s.slot.index()] = regs[s.src.index()] & mask;
                    },
                    .remat => unreachable,
                }
            }
            return .{ .regs = regs, .slots = slots };
        }
    };

    const s0 = mach.SpillSlot.fromIndex(0);
    const s1 = mach.SpillSlot.fromIndex(1);
    const s2 = mach.SpillSlot.fromIndex(2);
    const s3 = mach.SpillSlot.fromIndex(3);
    const s4 = mach.SpillSlot.fromIndex(4);

    // Case 1 (Repro 1): 3-copy cycle `[S0 <- scr, R0 <- S0, scr <- R0]`.
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendSlice(gpa, &.{.{ .size = 8, .alignment = 8 }});
        var cycle_tmp: mach.SpillSlot = .none;
        var out_edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer out_edits.deinit(gpa);

        const copies = [_]regalloc.ParallelCopy{
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .reg = scr }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r0 }, .src = .{ .spill = s0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = scr }, .src = .{ .reg = r0 }, .byte_size = 8 },
        };
        try regalloc.resolveParallelCopies(gpa, target, &copies, &slots, &cycle_tmp, &out_edits);

        const init_regs = [4]u64{ 0xAAAA_1111_2222_3333, 0, 0xCCCC_5555_6666_7777, 0 };
        const init_slots = [8]u64{ 0xBBBB_8888_9999_0000, 0, 0, 0, 0, 0, 0, 0 };
        const st = Sim.run(out_edits.items, init_regs, init_slots);
        try testing.expectEqual(init_regs[2], st.slots[0]); // S0 <- old scr
        try testing.expectEqual(init_slots[0], st.regs[0]); // R0 <- old S0
        try testing.expectEqual(init_regs[0], st.regs[2]); // scr <- old R0
    }

    // Case 2 (Repro 2): 2-copy swap `[S0 <- scr, scr <- S0]` (must not alias `cycle_tmp_slot` when saving `scr`!).
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendSlice(gpa, &.{.{ .size = 8, .alignment = 8 }});
        var cycle_tmp: mach.SpillSlot = .none;
        var out_edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer out_edits.deinit(gpa);

        const copies = [_]regalloc.ParallelCopy{
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .reg = scr }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = scr }, .src = .{ .spill = s0 }, .byte_size = 8 },
        };
        try regalloc.resolveParallelCopies(gpa, target, &copies, &slots, &cycle_tmp, &out_edits);

        const init_regs = [4]u64{ 0, 0, 0xDEAD_BEEF_CAFE_BABE, 0 };
        const init_slots = [8]u64{ 0x1234_5678_9ABC_DEF0, 0, 0, 0, 0, 0, 0, 0 };
        const st = Sim.run(out_edits.items, init_regs, init_slots);
        try testing.expectEqual(init_regs[2], st.slots[0]); // S0 <- old scr
        try testing.expectEqual(init_slots[0], st.regs[2]); // scr <- old S0
    }

    // Case 3 (Multi-width scratch reads): 8B read `{ S1 <- scr, 8 }` followed by 4B read `{ S2 <- scr, 4 }`
    // while `{ S3 <- S4, 8 }` must save/restore `scr` (forced because `{ S1 <- scr }` and `{ scr <- S1 }` cycle!).
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendNTimes(gpa, .{ .size = 8, .alignment = 8 }, 5);
        var cycle_tmp: mach.SpillSlot = .none;
        var out_edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer out_edits.deinit(gpa);

        const copies = [_]regalloc.ParallelCopy{
            .{ .class = .gp, .dst = .{ .spill = s3 }, .src = .{ .spill = s4 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s1 }, .src = .{ .reg = scr }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s2 }, .src = .{ .reg = scr }, .byte_size = 4 },
            .{ .class = .gp, .dst = .{ .reg = scr }, .src = .{ .spill = s1 }, .byte_size = 8 },
        };
        try regalloc.resolveParallelCopies(gpa, target, &copies, &slots, &cycle_tmp, &out_edits);

        const init_regs = [4]u64{ 0, 0, 0xFEDC_BA98_7654_3210, 0 };
        const init_slots = [8]u64{ 0, 0x1111_2222_3333_4444, 0, 0, 0x5555_6666_7777_8888, 0, 0, 0 };
        const st = Sim.run(out_edits.items, init_regs, init_slots);
        try testing.expectEqual(init_regs[2], st.slots[1]); // S1 <- full 64-bit old scr!
        try testing.expectEqual(init_regs[2] & 0xffff_ffff, st.slots[2]); // S2 <- low 32-bit old scr!
        try testing.expectEqual(init_slots[1], st.regs[2]); // scr <- old S1
        try testing.expectEqual(init_slots[4], st.slots[3]); // S3 <- old S4
    }

    // Case 4 (Spill-to-spill cycle while `scr` is occupied): `[S0 <- S1, S1 <- S0, scr <- S0]`.
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendNTimes(gpa, .{ .size = 8, .alignment = 8 }, 2);
        var cycle_tmp: mach.SpillSlot = .none;
        var out_edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer out_edits.deinit(gpa);

        const copies = [_]regalloc.ParallelCopy{
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .spill = s1 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s1 }, .src = .{ .spill = s0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = scr }, .src = .{ .spill = s0 }, .byte_size = 8 },
        };
        try regalloc.resolveParallelCopies(gpa, target, &copies, &slots, &cycle_tmp, &out_edits);

        const init_regs = [4]u64{ 0, 0, 0, 0 };
        const init_slots = [8]u64{ 0xAAAA_0000_AAAA_0000, 0xBBBB_1111_BBBB_1111, 0, 0, 0, 0, 0, 0 };
        const st = Sim.run(out_edits.items, init_regs, init_slots);
        try testing.expectEqual(init_slots[1], st.slots[0]); // S0 <- old S1
        try testing.expectEqual(init_slots[0], st.slots[1]); // S1 <- old S0
        try testing.expectEqual(init_slots[0], st.regs[2]); // scr <- old S0
    }
}

test "Phase 5 Rank 5.2 & 5.4A: legalizeInst avoids def self-clobber on spilled use reloads and eliminates dead non-live-out home spill stores" {
    const gpa = testing.allocator;

    // 1. Rank 5.2 Positive: 4 allocatable GP regs (r0..r3) + spilled base pointer `v_ptr`.
    //    Four consecutive loads `d0..d3 = load [v_ptr]` define fresh live values that fill
    //    r0..r3. Avoiding `inst_def_mask` and picking from the high end of already-used free
    //    regs keeps `v_ptr` cached in r3 across loads 0..2 and overwrites r3 only on load 3 ->
    //    ONLY 1 `load_spill` total instead of 4!
    {
        const target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_1111, // r0, r1, r2, r3
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_1111,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(4),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("p5_rank52_avoid_def_self_clobber", target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const v_ptr = try vf.addBlockParam(gpa, bb0, .gp, 8);
        // Pin `v_ptr` to spill by making 4 live values `d0..d3` overlap a long-lived `v_ptr`
        // (and use `v_ptr` again after `d0..d3` with lower weight than `d0..d3`).
        const d0 = try vf.addVReg(gpa, .gp, 4);
        const d1 = try vf.addVReg(gpa, .gp, 4);
        const d2 = try vf.addVReg(gpa, .gp, 4);
        const d3 = try vf.addVReg(gpa, .gp, 4);
        const ld0 = try vf.appendInst(gpa, bb0, 10, &.{ .{ .vreg = d0, .kind = .def }, .{ .vreg = v_ptr, .kind = .use } }, .{});
        const ld1 = try vf.appendInst(gpa, bb0, 10, &.{ .{ .vreg = d1, .kind = .def }, .{ .vreg = v_ptr, .kind = .use } }, .{});
        const ld2 = try vf.appendInst(gpa, bb0, 10, &.{ .{ .vreg = d2, .kind = .def }, .{ .vreg = v_ptr, .kind = .use } }, .{});
        const ld3 = try vf.appendInst(gpa, bb0, 10, &.{ .{ .vreg = d3, .kind = .def }, .{ .vreg = v_ptr, .kind = .use } }, .{});
        // Heavy uses of d0..d3 across a dummy loop-like sequence so d0..d3 get r0..r3 and v_ptr spills.
        for (0..6) |_| {
            _ = try vf.appendInst(gpa, bb0, 11, &.{
                .{ .vreg = d0, .kind = .use },
                .{ .vreg = d1, .kind = .use },
                .{ .vreg = d2, .kind = .use },
                .{ .vreg = d3, .kind = .use },
            }, .{});
        }
        // Final use of `v_ptr` at return so `v_ptr` stays live across all 4 loads and spills!
        _ = try vf.appendInst(gpa, bb0, 12, &.{
            .{ .vreg = d0, .kind = .use },
            .{ .vreg = d1, .kind = .use },
            .{ .vreg = d2, .kind = .use },
            .{ .vreg = d3, .kind = .use },
            .{ .vreg = v_ptr, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        // Confirm `v_ptr` actually spilled (otherwise test isn't exercising reload selection!).
        try testing.expect(res.vreg_homes[v_ptr.index()] == .spill);
        const ptr_slot = res.vreg_homes[v_ptr.index()].spill;
        var ptr_reloads: u32 = 0;
        for ([_]mach.VInstId{ ld0, ld1, ld2, ld3 }) |iid| {
            for (res.beforeInstEdits(iid)) |ed| {
                if (ed == .load_spill and ed.load_spill.slot == ptr_slot) ptr_reloads += 1;
            }
        }
        // Must reload `v_ptr` AT MOST ONCE across all 4 consecutive loads!
        try testing.expectEqual(@as(u32, 1), ptr_reloads);
    }

    // 2. Rank 5.2 Negative: when ONLY ONE free GP reg exists and it IS the instruction's def
    //    home (`non_def_mask == 0`), `legalizeInst` MUST cleanly fall back without error or
    //    emergency live-through spill.
    {
        const target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0011, // r0, r1
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("p5_rank52_neg_single_free", target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const keep = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const ptr = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const d0 = try vf.addVReg(gpa, .gp, 4);
        const ld = try vf.appendInst(gpa, bb0, 10, &.{ .{ .vreg = d0, .kind = .def }, .{ .vreg = ptr, .kind = .use } }, .{});
        for (0..4) |_| {
            _ = try vf.appendInst(gpa, bb0, 11, &.{ .{ .vreg = keep, .kind = .use }, .{ .vreg = d0, .kind = .use } }, .{});
        }
        _ = try vf.appendInst(gpa, bb0, 12, &.{ .{ .vreg = keep, .kind = .use }, .{ .vreg = d0, .kind = .use }, .{ .vreg = ptr, .kind = .use } }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);
        try testing.expect(res.vreg_homes[ptr.index()] == .spill);
        try testing.expect(res.vreg_homes[d0.index()] == .reg);
        // Must allocate cleanly with zero emergency save on `ld` (`ptr` reloads into `d0`'s reg).
        for (res.beforeInstEdits(ld)) |ed| {
            try testing.expect(ed != .store_spill);
        }
    }

    // 3. Rank 5.4A Positive + Negative: dead home `store_spill` for a single-block spilled temp
    //    (not live-out!) MUST be deleted, while a live-out home `store_spill` MUST be preserved!
    {
        const target: mach.TargetDesc = .{
            .gp_allocatable = 0b0000_0011, // r0, r1
            .fp_allocatable = 0b0000_0001,
            .gp_caller_saved = 0b0000_0011,
            .gp_callee_saved = 0,
            .fp_caller_saved = 0b0000_0001,
            .fp_callee_saved = 0,
            .scratch_gp = mach.PhysReg.fromIndex(2),
            .scratch_fp = mach.PhysReg.fromIndex(1),
        };
        var vf = mach.VFunc.init("p5_rank54a_dead_home_store", target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const a = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const b = try vf.addBlockParam(gpa, bb0, .gp, 8);
        const dead_tmp = try vf.addVReg(gpa, .gp, 8);
        const live_val = try vf.addVReg(gpa, .gp, 8);
        const acc = try vf.addVReg(gpa, .gp, 8);

        // Define `live_val` (spilled, live-out into bb1!) and `dead_tmp` (spilled, used ONLY
        // by the immediately following instruction in bb0 and NOT live-out!).
        const def_live = try vf.appendInst(gpa, bb0, 20, &.{ .{ .vreg = live_val, .kind = .def }, .{ .vreg = a, .kind = .use } }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        const def_dead = try vf.appendInst(gpa, bb0, 20, &.{ .{ .vreg = dead_tmp, .kind = .def }, .{ .vreg = b, .kind = .use } }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        // Consume `dead_tmp` immediately (forward spill cache eliminates its reload!).
        _ = try vf.appendInst(gpa, bb0, 21, &.{
            .{ .vreg = acc, .kind = .def },
            .{ .vreg = a, .kind = .use },
            .{ .vreg = dead_tmp, .kind = .use },
        }, .{ .flags = .{ .allow_scratch_gp_temp = true } });
        // Keep `a` and `b` heavily used so `dead_tmp` and `live_val` spill.
        for (0..4) |_| {
            _ = try vf.appendInst(gpa, bb0, 22, &.{ .{ .vreg = a, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
        }
        _ = try vf.appendInst(gpa, bb0, 23, &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb1, &.{});

        const fin0 = try vf.addVReg(gpa, .gp, 8);
        const fin1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, 24, &.{ .{ .vreg = fin0, .kind = .def }, .{ .vreg = a, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb1, 24, &.{ .{ .vreg = fin1, .kind = .def }, .{ .vreg = fin0, .kind = .use }, .{ .vreg = acc, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb1, 25, &.{
            .{ .vreg = fin1, .kind = .use },
            .{ .vreg = live_val, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var res = try regalloc.allocate(gpa, &vf);
        defer res.deinit(gpa);

        // Confirm `dead_tmp` and `live_val` both got home spill slots.
        try testing.expect(res.vreg_homes[dead_tmp.index()] == .spill);
        try testing.expect(res.vreg_homes[live_val.index()] == .spill);
        const dead_slot = res.vreg_homes[dead_tmp.index()].spill;
        const live_slot = res.vreg_homes[live_val.index()].spill;

        // Dead home spill store for `dead_tmp` MUST be eliminated!
        var dead_stores: u32 = 0;
        for (res.afterInstEdits(def_dead)) |ed| {
            if (ed == .store_spill and ed.store_spill.slot == dead_slot) dead_stores += 1;
        }
        try testing.expectEqual(@as(u32, 0), dead_stores);

        // Live-out home spill store for `live_val` MUST be preserved!
        var live_stores: u32 = 0;
        for (res.afterInstEdits(def_live)) |ed| {
            if (ed == .store_spill and ed.store_spill.slot == live_slot) live_stores += 1;
        }
        try testing.expectEqual(@as(u32, 1), live_stores);
    }
}

test "P0 regression: split live-through reg->spill across .at_target_entry edge preserves spill store" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Construct a VFunc where VReg `v` (like `num_blocks` in `emitMir`):
    // - is defined in a register in `bb0` (`vreg_homes[v] == .reg`),
    // - crosses a call in `bb1` (a 2-successor `.at_target_entry` block) with >= 2 local
    //   uses before and after the call so Strategy 1 keeps pre/post-call segments in a
    //   callee-saved reg `R` while the 0-weight call-bridge stays bundled with `bb2` and
    //   spills to slot `S`,
    // - enters `bb2` in `.spill(S)` (because `bb2` has higher-priority live values
    //   occupying all callee-saved regs across a call).
    //
    // Bug without fix:
    // 1. `runForwardSpillCachePass` keeps `before_inst[call]: store_spill(S, R)`, drops
    //    `after_inst[call]: load_spill(R, S)` (callee-saved `R` unchanged across call), and
    //    drops `edge_edits[bb1 -> bb2]: store_spill(S, R)` (relying on `bb1`'s store).
    // 2. `eliminateDeadBlockSpillStores` checks only `homeAtBlockEnd(v, bb1)` (`.reg(R)`)
    //    and `vreg_homes[v]` (`.reg(...)`), misses `homeAtBlockStart(v, bb2) == .spill(S)`,
    //    and deletes `before_inst[call]: store_spill(S, R)` too — leaving `S` uninitialized!
    var vf = mach.VFunc.init("p0_split_live_through_spill_store", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb1 = try vf.addBlock(gpa);
    const bb2 = try vf.addBlock(gpa);
    const bb3 = try vf.addBlock(gpa);
    const bb4 = try vf.addBlock(gpa);

    const v = try vf.addVReg(gpa, .gp, 8);
    const cond = try vf.addVReg(gpa, .gp, 8);
    const k1 = try vf.addVReg(gpa, .gp, 8);
    const k2 = try vf.addVReg(gpa, .gp, 8);

    // bb0: define `v` (in reg) and `cond`, plus `p0`, `p1` (occupying `r0`, `r1` in `bb1`
    //      before the call so `v`'s pre/post-call segments in `bb1` pick callee-saved `r2`!).
    const p0 = try vf.addVReg(gpa, .gp, 8);
    const p1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = v, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = cond, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p0, .kind = .def }}, .{ .payload = 100 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p1, .kind = .def }}, .{ .payload = 200 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb1, &.{});

    // bb1: 5 uses of `v` before a call and 5 uses of `v` after the call (so Strategy 1 splits
    //      `v` into `fit_buf = {bb0, bb1_pre, bb1_post, bb4}` in callee-saved `r2` and
    //      `rest_buf = {bb1_bridge, bb2}` which spills to `S`!), with NO unrelated spill to `S`
    //      after the call so `cache[r2] == S` reaches the `.at_target_entry` edge `bb1 -> bb2`!
    const call_res1 = try vf.addVReg(gpa, .gp, 8);
    // Keep `p0`, `p1` hotter than `v` before the call so they claim `r0`, `r1`.
    var p_acc = p0;
    for (0..14) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = p_acc, .kind = .use }, .{ .vreg = p1, .kind = .use } }, .{});
        p_acc = nxt;
    }
    var prev_pre = p_acc;
    for (0..5) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = prev_pre, .kind = .use }, .{ .vreg = v, .kind = .use } }, .{});
        prev_pre = nxt;
    }
    _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = call_res1, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = prev_pre, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = p1, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_x86_target.gp_caller_saved,
        .clobbers_fp = mock_x86_target.fp_caller_saved,
    });
    // Post-call: `call_res1` (`r0`) + `q0` (`r1`, hotter than `v`) + `cond` (`r3`) + `v` (`r2`)
    // = 4 live GPRs (zero unrelated spills!), so `v`'s `fit_buf` picks callee-saved `r2`,
    // `bb1_bridge` + `bb2` spill to `S`, and `cache[r2] == S` reaches `br_if` untouched!
    const q0 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.mov_imm), &.{.{ .vreg = q0, .kind = .def }}, .{ .payload = 1 });
    var prev_post = call_res1;
    for (0..14) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = prev_post, .kind = .use }, .{ .vreg = q0, .kind = .use } }, .{});
        prev_post = nxt;
    }
    for (0..5) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = prev_post, .kind = .use }, .{ .vreg = v, .kind = .use } }, .{});
        prev_post = nxt;
    }
    const t5 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add2), &.{ .{ .vreg = t5, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = prev_post, .kind = .use }, .{ .vreg = q0, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb1, bb2, &.{});
    try vf.addEdge(gpa, bb1, bb3, &.{});

    // bb2: `k1` and `k2` are heavily used across a call, taking BOTH callee-saved regs (`r2, r3`)
    // ONLY in `bb2` — forcing `v` (only live-through `bb2` into `bb4` with 0 local uses in `bb2`!)
    // into `.spill(S)` on entry to `bb2`!
    const h0 = try vf.addVReg(gpa, .gp, 8);
    const h1 = try vf.addVReg(gpa, .gp, 8);
    const call_res2 = try vf.addVReg(gpa, .gp, 8);
    const fin0 = try vf.addVReg(gpa, .gp, 8);
    const fin1 = try vf.addVReg(gpa, .gp, 8);
    const fin2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k1, .kind = .def }}, .{ .payload = 100 });
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k2, .kind = .def }}, .{ .payload = 200 });
    for (0..12) |_| {
        const tmp = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.add3), &.{ .{ .vreg = tmp, .kind = .def }, .{ .vreg = k1, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    }
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.add3), &.{ .{ .vreg = h0, .kind = .def }, .{ .vreg = k1, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.add3), &.{ .{ .vreg = h1, .kind = .def }, .{ .vreg = h0, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = call_res2, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = h1, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = t5, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_x86_target.gp_caller_saved,
        .clobbers_fp = mock_x86_target.fp_caller_saved,
    });
    for (0..12) |_| {
        const tmp = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.add3), &.{ .{ .vreg = tmp, .kind = .def }, .{ .vreg = k1, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    }
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.add3), &.{ .{ .vreg = fin0, .kind = .def }, .{ .vreg = k1, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.add3), &.{ .{ .vreg = fin1, .kind = .def }, .{ .vreg = fin0, .kind = .use }, .{ .vreg = call_res2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb2, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb2, bb4, &.{});

    // bb4: consumes `v` after `bb2` (so `v` crosses `bb2` with 0 local uses in `bb2`!).
    _ = try vf.appendInst(gpa, bb4, @backingInt(MockOp.add3), &.{ .{ .vreg = fin2, .kind = .def }, .{ .vreg = fin1, .kind = .use }, .{ .vreg = v, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb4, @backingInt(MockOp.ret_gp), &.{.{ .vreg = fin2, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    // bb3: alternate branch (uses `t5`).
    _ = try vf.appendInst(gpa, bb3, @backingInt(MockOp.ret_gp), &.{.{ .vreg = t5, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var res = try regalloc.allocate(gpa, &vf);
    defer res.deinit(gpa);

    // Expected result for v = 7, cond = 1:
    // p_acc = 100 + 14 * 200 = 2900; prev_pre = 2900 + 5 * 7 = 2935
    // call_res1 = 2935 * 10 + 200 = 29550
    // prev_post = 29550 + 14 * 1 + 5 * 7 = 29599; t5 = 29599 + 1 = 29600
    // h0 = 300; h1 = 400; call_res2 = 400 * 10 + 29600 = 33600
    // fin0 = 300; fin1 = 33900; fin2 = 33900 + 7 = 33907
    const got = try verifyAndRunAllocated(gpa, &vf, &res, &.{ 7, 1 }, &.{});
    try testing.expectEqual(@as(u64, 33907), got);
    const got_alt = try verifyAndRunAllocated(gpa, &vf, &res, &.{ 7, 0 }, &.{});
    try testing.expectEqual(@as(u64, 29600), got_alt);
}
