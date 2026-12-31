const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const zest_build = std.zest.build_facade;

fn createTestBuilder(arena: std.mem.Allocator, io: Io) !*std.Build {
    const graph = try arena.create(std.Build.Graph);
    graph.* = .{
        .io = io,
        .arena = arena,
        .environ_map = std.process.Environ.Map.init(arena),
        .host = .{
            .query = .{},
            .result = try std.zig.system.resolveTargetQuery(io, .{}),
        },
        .generated_files = .empty,
        .zig_exe = "zest",
        .wip_configuration = .init(arena),
    };
    _ = try graph.wip_configuration.addString("");
    _ = try graph.wip_configuration.addString("root");
    return std.Build.create(graph, .cwd(), &.{});
}

test "std.zest.Build modules default to core_zest (.zest = true) and support opt-out" {
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    const raw_b = try createTestBuilder(arena, testing.io);
    var b = zest_build.Build.wrapWithAllocator(raw_b, testing.allocator);
    defer b.deinit();

    const target = b.standardTargetOptions();
    const optimize = b.standardOptimizeOption();
    try testing.expect(target.isValid());

    const core_mod = b.addModule("core", .{
        .root_source_file = "src/root.zest",
        .target = target,
        .optimize = optimize,
    });
    const raw_core = b.tryResolveModule(core_mod).?;
    try testing.expectEqual(@as(?bool, true), raw_core.zest);
    try testing.expectEqual(@as(?bool, null), raw_core.link_libc);
    try testing.expect(raw_b.modules.get("core") == raw_core);

    const shim_mod = b.createModule(.{
        .root_source_file = "src/shim.zig",
        .target = target,
        .optimize = optimize,
        .mode = .zig_unsafe,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core_mod }},
    });
    const raw_shim = b.tryResolveModule(shim_mod).?;
    try testing.expectEqual(@as(?bool, false), raw_shim.zest);
    try testing.expectEqual(@as(?bool, true), raw_shim.link_libc);
    try testing.expect(raw_shim.import_table.get("core") == raw_core);

    // Runtime slice imports must also work cleanly (not only comptime tuples).
    const Imp = struct { name: []const u8, module: zest_build.ModuleHandle };
    const runtime_imports = [_]Imp{
        .{ .name = "rt_core", .module = core_mod },
    };
    const rt_slice: []const Imp = &runtime_imports;
    const rt_mod = b.createModule(.{
        .root_source_file = "src/rt.zest",
        .target = target,
        .optimize = optimize,
        .imports = rt_slice,
    });
    try testing.expect(b.tryResolveModule(rt_mod).?.import_table.get("rt_core") == raw_core);
}

test "std.zest.Build wires executable, test, run, args, filters, and step dependencies" {
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    const raw_b = try createTestBuilder(arena, testing.io);
    var b = zest_build.Build.wrapWithAllocator(raw_b, testing.allocator);
    defer b.deinit();

    const target = b.standardTargetOptions();
    const optimize = b.standardOptimizeOption();

    const root_mod = b.createModule(.{
        .root_source_file = "src/main.zest",
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{
        .name = "app",
        .root_module = root_mod,
    });
    try testing.expect(exe.isValid());
    const raw_exe = b.tryResolveCompile(exe).?;
    try testing.expectEqualStrings("app", raw_exe.name);
    try testing.expectEqual(std.Build.Step.Compile.Kind.exe, raw_exe.kind);

    b.installArtifact(exe);
    const install_step = b.getInstallStep();
    const raw_install = b.tryResolveStep(install_step).?;
    try testing.expect(raw_install == raw_b.getInstallStep());
    try testing.expectEqual(@as(usize, 1), raw_install.dependencies.items.len);

    const run_cmd = b.addRunArtifact(exe);
    try testing.expect(run_cmd.isValid());
    run_cmd.addPassthruArgs();
    run_cmd.addArgs(&.{ "--flag", "value" });
    const rt_args_buf = [_][]const u8{ "--rt", "arg" };
    const rt_args: []const []const u8 = &rt_args_buf;
    run_cmd.addArgs(rt_args);
    run_cmd.addArgs(&.{});
    const raw_run = b.tryResolveRun(run_cmd).?;
    try testing.expect(raw_run.argv.items.len >= 5);
    try testing.expectEqualStrings("--flag", raw_run.argv.items[raw_run.argv.items.len - 4].bytes);
    try testing.expectEqualStrings("value", raw_run.argv.items[raw_run.argv.items.len - 3].bytes);
    try testing.expectEqualStrings("--rt", raw_run.argv.items[raw_run.argv.items.len - 2].bytes);
    try testing.expectEqualStrings("arg", raw_run.argv.items[raw_run.argv.items.len - 1].bytes);

    const run_step = b.step("run", "Run app");
    run_step.dependOn(run_cmd.step());
    const raw_run_step = b.tryResolveStep(run_step).?;
    try testing.expectEqual(@as(usize, 1), raw_run_step.dependencies.items.len);
    try testing.expect(raw_run_step.dependencies.items[0] == &raw_run.step);

    const tests = b.addTest(.{
        .name = "unit-tests",
        .root_module = root_mod,
        .filters = &.{ "alpha", "beta" },
    });
    const rt_filters_buf = [_][]const u8{"gamma"};
    const rt_filters: []const []const u8 = &rt_filters_buf;
    const tests_rt = b.addTest(.{
        .name = "unit-tests-rt",
        .root_module = root_mod,
        .filters = rt_filters,
    });
    const raw_tests = b.tryResolveCompile(tests).?;
    try testing.expectEqual(std.Build.Step.Compile.Kind.@"test", raw_tests.kind);
    try testing.expectEqualStrings("unit-tests", raw_tests.name);
    try testing.expectEqual(@as(usize, 2), raw_tests.filters.len);
    try testing.expectEqualStrings("alpha", raw_tests.filters[0]);
    try testing.expectEqualStrings("beta", raw_tests.filters[1]);
    try testing.expectEqual(@as(usize, 1), b.tryResolveCompile(tests_rt).?.filters.len);
    try testing.expectEqualStrings("gamma", b.tryResolveCompile(tests_rt).?.filters[0]);
}

test "std.zest.Build invalid, forged, stale, and cross-builder handles are rejected safely" {
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    try testing.expect(!zest_build.Target.invalid.isValid());
    try testing.expect(!zest_build.ModuleHandle.invalid.isValid());
    try testing.expect(!zest_build.CompileHandle.invalid.isValid());
    try testing.expect(!zest_build.RunHandle.invalid.isValid());
    try testing.expect(!zest_build.StepHandle.invalid.isValid());
    try testing.expect(!zest_build.RunHandle.invalid.step().isValid());

    const raw_a = try createTestBuilder(arena, testing.io);
    const raw_b = try createTestBuilder(arena, testing.io);
    var a = zest_build.Build.wrapWithAllocator(raw_a, testing.allocator);
    var b = zest_build.Build.wrapWithAllocator(raw_b, testing.allocator);

    const target_a = a.standardTargetOptions();
    const mod_a = a.createModule(.{ .root_source_file = "src/a.zest", .target = target_a });
    const exe_a = a.addExecutable(.{ .name = "a", .root_module = mod_a });
    const run_a = a.addRunArtifact(exe_a);
    const step_a = a.step("sa", "step a");

    // Forged and cross-builder handles must resolve to null.
    try testing.expect(b.tryResolveModule(mod_a) == null);
    try testing.expect(b.tryResolveTarget(target_a) == null);
    try testing.expect(b.tryResolveCompile(exe_a) == null);
    try testing.expect(b.tryResolveRun(run_a) == null);
    try testing.expect(b.tryResolveStep(step_a) == null);
    try testing.expect(b.tryResolveModule(.{ .builder_id = 9999, .builder_gen = 1, .id = 0, .gen = 1 }) == null);

    // After deinit(), previously valid handles must be rejected as stale.
    a.deinit();
    try testing.expect(a.tryResolveModule(mod_a) == null);
    try testing.expect(a.tryResolveTarget(target_a) == null);
    try testing.expect(a.tryResolveCompile(exe_a) == null);
    try testing.expect(a.tryResolveRun(run_a) == null);
    try testing.expect(a.tryResolveStep(step_a) == null);
    try testing.expect(!run_a.step().isValid());

    b.deinit();
}

test "std.zest.Build monotonic generation prevents ABA aliasing after registry drains to zero" {
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    const raw_1 = try createTestBuilder(arena, testing.io);
    var b1 = zest_build.Build.wrapWithAllocator(raw_1, testing.allocator);
    const target_1 = b1.standardTargetOptions();
    const mod_1 = b1.createModule(.{ .root_source_file = "src/one.zest", .target = target_1 });
    const exe_1 = b1.addExecutable(.{ .name = "one", .root_module = mod_1 });
    const run_1 = b1.addRunArtifact(exe_1);
    const step_1 = b1.step("one", "first");
    const saved_b1 = b1;

    // Drain registry live_count to zero.
    b1.deinit();

    // Wrap a brand-new builder after draining to zero; its generation must differ.
    const raw_2 = try createTestBuilder(arena, testing.io);
    var b2 = zest_build.Build.wrapWithAllocator(raw_2, testing.allocator);
    defer b2.deinit();
    const target_2 = b2.standardTargetOptions();
    const mod_2 = b2.createModule(.{ .root_source_file = "src/two.zest", .target = target_2 });
    const exe_2 = b2.addExecutable(.{ .name = "two", .root_module = mod_2 });
    _ = b2.addRunArtifact(exe_2);
    _ = b2.step("two", "second");

    try testing.expect(b2.gen != saved_b1.gen);
    try testing.expect(!saved_b1.isValid());
    try testing.expect(b2.tryResolveTarget(target_1) == null);
    try testing.expect(b2.tryResolveModule(mod_1) == null);
    try testing.expect(b2.tryResolveCompile(exe_1) == null);
    try testing.expect(b2.tryResolveRun(run_1) == null);
    try testing.expect(b2.tryResolveStep(step_1) == null);
    try testing.expect(!run_1.step().isValid());
}

test "std.Build.runPackageScript dispatches both void and !void build.zest scripts" {
    var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    const VoidScript = struct {
        pub fn build(b: *std.zest.Build) void {
            const target = b.standardTargetOptions();
            const mod = b.addModule("void_pkg", .{
                .root_source_file = "src/root.zest",
                .target = target,
            });
            _ = b.addExecutable(.{ .name = "void_app", .root_module = mod });
        }
    };

    const ErrUnionScript = struct {
        pub fn build(b: *std.zest.Build) !void {
            const target = b.standardTargetOptions();
            const mod = b.addModule("err_pkg", .{
                .root_source_file = "src/root.zest",
                .target = target,
            });
            _ = b.addExecutable(.{ .name = "err_app", .root_module = mod });
        }
    };

    const raw_void = try createTestBuilder(arena, testing.io);
    raw_void.runPackageScript(VoidScript);
    const void_mod = raw_void.modules.get("void_pkg").?;
    try testing.expectEqual(@as(?bool, true), void_mod.zest);

    const raw_err = try createTestBuilder(arena, testing.io);
    raw_err.runPackageScript(ErrUnionScript);
    const err_mod = raw_err.modules.get("err_pkg").?;
    try testing.expectEqual(@as(?bool, true), err_mod.zest);
}

test "build script discovery prefers build.zest over build.zig" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Empty dir -> null
    try testing.expectEqual(@as(?[]const u8, null), std.zig.findBuildFileBasename(io, tmp.dir));

    // Only build.zig -> fallback
    {
        const f = try tmp.dir.createFile(io, "build.zig", .{});
        f.close(io);
    }
    try testing.expectEqualStrings("build.zig", std.zig.findBuildFileBasename(io, tmp.dir).?);

    // Both build.zig and build.zest -> prefers build.zest
    {
        const f = try tmp.dir.createFile(io, "build.zest", .{});
        f.close(io);
    }
    try testing.expectEqualStrings("build.zest", std.zig.findBuildFileBasename(io, tmp.dir).?);
}

test "std.zest.Build concurrent tryResolve/isValid racing Build.deinit has no UAF" {
    if (@import("builtin").single_threaded) return error.SkipZigTest;

    const iterations: usize = 200;
    for (0..iterations) |_| {
        var arena_inst = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena_inst.deinit();
        const arena = arena_inst.allocator();

        const raw_a = try createTestBuilder(arena, testing.io);
        var b_a = zest_build.Build.wrapWithAllocator(raw_a, testing.allocator);
        const target_a = b_a.standardTargetOptions();
        const mod_a = b_a.createModule(.{ .root_source_file = "src/a.zest", .target = target_a });
        const exe_a = b_a.addExecutable(.{ .name = "a", .root_module = mod_a });
        const run_a = b_a.addRunArtifact(exe_a);
        const step_a = b_a.step("sa", "step a");

        const raw_b = try createTestBuilder(arena, testing.io);
        var b_b = zest_build.Build.wrapWithAllocator(raw_b, testing.allocator);
        defer b_b.deinit();
        const target_b = b_b.standardTargetOptions();
        const mod_b = b_b.createModule(.{ .root_source_file = "src/b.zest", .target = target_b });

        const saved_a = b_a;
        const Reader = struct {
            fn run(
                b: *const zest_build.Build,
                target: zest_build.Target,
                mod: zest_build.ModuleHandle,
                exe: zest_build.CompileHandle,
                run_h: zest_build.RunHandle,
                step_h: zest_build.StepHandle,
                other_b: *const zest_build.Build,
                other_mod: zest_build.ModuleHandle,
            ) void {
                for (0..64) |_| {
                    _ = b.isValid();
                    _ = b.tryResolveTarget(target);
                    _ = b.tryResolveModule(mod);
                    _ = b.tryResolveCompile(exe);
                    _ = b.tryResolveRun(run_h);
                    _ = b.tryResolveStep(step_h);
                    _ = run_h.step();
                    _ = exe.step();
                    // Distinct live builder must stay valid throughout.
                    if (other_b.tryResolveModule(other_mod) == null) {
                        @panic("concurrent distinct builder became invalid");
                    }
                }
            }
        };

        var t1 = try std.Thread.spawn(.{}, Reader.run, .{ &saved_a, target_a, mod_a, exe_a, run_a, step_a, &b_b, mod_b });
        var t2 = try std.Thread.spawn(.{}, Reader.run, .{ &saved_a, target_a, mod_a, exe_a, run_a, step_a, &b_b, mod_b });
        b_a.deinit();
        t1.join();
        t2.join();

        try testing.expect(!saved_a.isValid());
        try testing.expect(saved_a.tryResolveModule(mod_a) == null);
        try testing.expect(b_b.isValid());
        try testing.expect(b_b.tryResolveModule(mod_b) != null);
    }
}
