//! Core-Zest-safe handle-based facade over `*std.Build` (`std.zest.Build`).
//!
//! Why: Upstream `*std.Build` embeds raw pointers and `HashMap`s with `Ref` keys
//! that fail `zest.core.type_wall` when imported from a `-fzest` / `.zest` build
//! script. Exposing only pure `Value`-universe generational handles `(builder_id,
//! builder_gen, id, gen)` lets `build.zest` compile under strict Core Zest
//! verification with zero raw pointers, zero `*std.Build` exposure, and zero
//! escape hatches.
//!
//! How:
//! - This `.zig` substrate owns an internal generational `HandleTable` registry
//!   mapping opaque `Build` handles to `BuilderEntry` records, each holding the
//!   underlying `*std.Build` and per-category generational tables (`targets`,
//!   `modules`, `compiles`, `runs`, `steps`).
//! - Generation `0` is reserved as the invalid sentinel; retired slots increment
//!   their generation (and retire permanently at `maxInt(u32)`) so stale, forged,
//!   or cross-builder handles can never alias live build graph objects.
//! - Every module created through `addModule` / `createModule` defaults to
//!   `VerificationMode.core_zest` (`.zest = true`), with opt-out via
//!   `.mode = .zig_unsafe` for thin unsafe `.zig` substrates.
//! - `std.Build.runPackageScript` wraps `*std.Build` in `Build.wrap(b)` with
//!   `defer zest_b.deinit()` whenever a package script's `build` function takes
//!   `*std.zest.Build`.

const std = @import("../std.zig");
const builtin = @import("builtin");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

/// Verification policy for modules created via `std.zest.Build`.
///
/// Using an explicit enum (rather than a raw `bool`) makes opt-outs to unsafe
/// `.zig` substrates self-documenting at every call site.
pub const VerificationMode = enum {
    /// Enforce Core Zest static safety verification (`.zest = true`). Default.
    core_zest,
    /// Disable Core Zest verification (`.zest = false`) for thin unsafe `.zig` substrates.
    zig_unsafe,
};

/// Optimization level passed to `addModule` / `createModule` (re-export of `std.builtin.Optimize`).
pub const OptimizeMode = std.builtin.Optimize;

/// Opaque `Value`-universe handle referencing a resolved build target.
pub const Target = struct {
    builder_id: u32 = 0,
    builder_gen: u32 = 0,
    id: u32 = 0,
    gen: u32 = 0,

    /// Canonical invalid sentinel.
    pub const invalid: Target = .{};

    /// Returns `true` iff this handle carries non-zero builder and slot generations.
    pub fn isValid(self: Target) bool {
        return self.builder_gen != 0 and self.gen != 0;
    }
};

/// Opaque `Value`-universe handle referencing a build module (`*std.Build.Module`).
pub const ModuleHandle = struct {
    builder_id: u32 = 0,
    builder_gen: u32 = 0,
    id: u32 = 0,
    gen: u32 = 0,

    /// Canonical invalid sentinel.
    pub const invalid: ModuleHandle = .{};

    /// Returns `true` iff this handle carries non-zero builder and slot generations.
    pub fn isValid(self: ModuleHandle) bool {
        return self.builder_gen != 0 and self.gen != 0;
    }

    /// Registers `module` in `self`'s import table under `name`.
    ///
    /// Panics if either handle is invalid, stale, or belongs to a different builder.
    pub fn addImport(self: ModuleHandle, name: []const u8, module: ModuleHandle) void {
        if (self.builder_id != module.builder_id or self.builder_gen != module.builder_gen) {
            @panic("std.zest.Build: cannot add import across different builders");
        }
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.builder_id, self.builder_gen) orelse
            @panic("std.zest.Build: invalid or stale ModuleHandle builder");
        const self_mod = entry.modules.get(self.id, self.gen) orelse
            @panic("std.zest.Build: invalid or stale ModuleHandle");
        const dep_mod = entry.modules.get(module.id, module.gen) orelse
            @panic("std.zest.Build: invalid or stale imported ModuleHandle");
        self_mod.*.addImport(name, dep_mod.*);
    }
};

/// Opaque `Value`-universe handle referencing a compile artifact (`*std.Build.Step.Compile`).
pub const CompileHandle = struct {
    builder_id: u32 = 0,
    builder_gen: u32 = 0,
    id: u32 = 0,
    gen: u32 = 0,

    /// Canonical invalid sentinel.
    pub const invalid: CompileHandle = .{};

    /// Returns `true` iff this handle carries non-zero builder and slot generations.
    pub fn isValid(self: CompileHandle) bool {
        return self.builder_gen != 0 and self.gen != 0;
    }

    /// Returns the `StepHandle` associated with this compile artifact, or `StepHandle.invalid`.
    pub fn step(self: CompileHandle) StepHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.builder_id, self.builder_gen) orelse return .invalid;
        const c_entry = entry.compiles.get(self.id, self.gen) orelse return .invalid;
        return c_entry.step_handle;
    }

    /// Appends a unit test filter string to a test compile step.
    ///
    /// Panics if `self` is invalid, stale, belongs to a destroyed `Build`, or
    /// refers to a non-test compile artifact.
    pub fn addFilter(self: CompileHandle, filter: []const u8) void {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.builder_id, self.builder_gen) orelse
            @panic("std.zest.Build: invalid or stale CompileHandle builder");
        const c_entry = entry.compiles.get(self.id, self.gen) orelse
            @panic("std.zest.Build: invalid or stale CompileHandle");
        const compile = c_entry.raw;
        if (compile.kind != .@"test" and compile.kind != .test_obj) {
            @panic("std.zest.Build: addFilter requires a test compile step");
        }
        const graph = compile.step.owner.graph;
        const arena = graph.arena;
        const old = compile.filters;
        const grown = arena.alloc([]const u8, old.len + 1) catch @panic("std.zest.Build: OOM growing test filters");
        @memcpy(grown[0..old.len], old);
        grown[old.len] = graph.dupeString(filter);
        compile.filters = grown;
    }
};

/// Opaque `Value`-universe handle referencing a run step (`*std.Build.Step.Run`).
pub const RunHandle = struct {
    builder_id: u32 = 0,
    builder_gen: u32 = 0,
    id: u32 = 0,
    gen: u32 = 0,

    /// Canonical invalid sentinel.
    pub const invalid: RunHandle = .{};

    /// Returns `true` iff this handle carries non-zero builder and slot generations.
    pub fn isValid(self: RunHandle) bool {
        return self.builder_gen != 0 and self.gen != 0;
    }

    /// Returns the underlying `StepHandle` for dependency wiring, or `StepHandle.invalid`.
    pub fn step(self: RunHandle) StepHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.builder_id, self.builder_gen) orelse return .invalid;
        const r_entry = entry.runs.get(self.id, self.gen) orelse return .invalid;
        return r_entry.step_handle;
    }

    /// Appends a single command-line argument to this run step.
    ///
    /// Panics if `self` is invalid, stale, or belongs to a destroyed `Build`.
    pub fn addArg(self: RunHandle, arg: []const u8) void {
        registry_lock.lock();
        defer registry_lock.unlock();
        const run_step = resolveRunLockedOrPanic(self);
        run_step.addArg(arg);
    }

    /// Forwards CLI arguments supplied after `--` on `zest build <step> -- ...`
    /// to this run step (mirrors `std.Build.Step.Run.addPassthruArgs`).
    ///
    /// Panics if `self` is invalid, stale, or belongs to a destroyed `Build`.
    pub fn addPassthruArgs(self: RunHandle) void {
        registry_lock.lock();
        defer registry_lock.unlock();
        const run_step = resolveRunLockedOrPanic(self);
        run_step.addPassthruArgs();
    }

    /// Appends a runtime slice of command-line arguments while holding `registry_lock`
    /// for the entire batch so neither `*BuilderEntry` nor `*std.Build.Step.Run`
    /// escapes the lock.
    fn addArgsSlice(self: RunHandle, args: []const []const u8) void {
        registry_lock.lock();
        defer registry_lock.unlock();
        const run_step = resolveRunLockedOrPanic(self);
        for (args) |arg| {
            run_step.addArg(arg);
        }
    }

    /// Appends multiple command-line arguments verbatim to this run step.
    ///
    /// Why `inline fn` over `args: anytype`: Core Zest's `type_wall` forbids
    /// `[]const []const u8` (pointer-to-pointer / slice-of-slice). Keeps
    /// `registry_lock` held across every access to `entry` / `run_step` so no
    /// internal pointer ever escapes the lock, including for empty `&.{}` / `.{}`
    /// (validated via `validateRunHandle`).
    ///
    /// Panics if `self` is invalid, stale, or belongs to a destroyed `Build`.
    pub inline fn addArgs(self: RunHandle, args: anytype) void {
        if (comptime isTupleOrArray(@TypeOf(args))) {
            const len = comptime blk: {
                const T = @TypeOf(args);
                const info = @typeInfo(T);
                const Inner = if (info == .pointer) info.pointer.child else T;
                break :blk switch (@typeInfo(Inner)) {
                    .array => |a| a.len,
                    .@"struct" => |s| s.field_names.len,
                    else => unreachable,
                };
            };
            if (comptime len == 0) {
                validateRunHandle(self);
                return;
            }
            inline for (args) |arg| {
                self.addArg(arg);
            }
        } else {
            self.addArgsSlice(args);
        }
    }
};

/// Opaque `Value`-universe handle referencing a build graph step (`*std.Build.Step`).
pub const StepHandle = struct {
    builder_id: u32 = 0,
    builder_gen: u32 = 0,
    id: u32 = 0,
    gen: u32 = 0,

    /// Canonical invalid sentinel.
    pub const invalid: StepHandle = .{};

    /// Returns `true` iff this handle carries non-zero builder and slot generations.
    pub fn isValid(self: StepHandle) bool {
        return self.builder_gen != 0 and self.gen != 0;
    }

    /// Declares that `self` depends on `other` (both must belong to the same live `Build`).
    ///
    /// Panics if either handle is invalid, stale, or from a different builder.
    pub fn dependOn(self: StepHandle, other: StepHandle) void {
        if (self.builder_id != other.builder_id or self.builder_gen != other.builder_gen) {
            @panic("std.zest.Build: cannot wire step dependency across different builders");
        }
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.builder_id, self.builder_gen) orelse
            @panic("std.zest.Build: invalid or stale StepHandle builder");
        const self_step = entry.steps.get(self.id, self.gen) orelse
            @panic("std.zest.Build: invalid or stale StepHandle");
        const other_step = entry.steps.get(other.id, other.gen) orelse
            @panic("std.zest.Build: invalid or stale dependency StepHandle");
        self_step.*.dependOn(other_step.*);
    }
};

/// Core-Zest-safe options for `Build.addModule` and `Build.createModule`.
///
/// Modules default to `mode = .core_zest` (`.zest = true`) so Core Zest safety is
/// opt-out rather than opt-in. `link_libc = false` maps to `null` in upstream
/// `std.Build.Module.CreateOptions` so dependencies that require libc are not rejected.
///
/// Note: `imports` is intentionally omitted from this concrete struct because
/// Core Zest's `type_wall` forbids `[]const ModuleImport` (a slice of `View` structs
/// containing `[]const u8`). Callers may either pass `.imports = &.{.{ .name = ..., .module = ... }}`
/// inline to `addModule`/`createModule` (which unrolls each import into `ModuleHandle.addImport`)
/// or call `mod.addImport(name, dep)` directly.
pub const ModuleOptions = struct {
    root_source_file: []const u8,
    target: ?Target = null,
    optimize: ?OptimizeMode = null,
    mode: VerificationMode = .core_zest,
    link_libc: bool = false,
};

/// Options for `Build.addExecutable`.
pub const ExecutableOptions = struct {
    name: []const u8,
    root_module: ModuleHandle,
};

/// Core-Zest-safe options for `Build.addTest`.
///
/// `filters` is omitted from this concrete struct because Core Zest's `type_wall`
/// forbids `[]const []const u8` (slice-of-slice). Pass an optional tuple
/// `.filters = &.{ "pattern" }` inline to `addTest` when filtering tests.
pub const TestOptions = struct {
    name: []const u8 = "test",
    root_module: ModuleHandle,
};

/// Pure `Value`-universe facade handle passed to `build.zest`'s `pub fn build(b: *std.zest.Build) void`.
///
/// Contains only `(id, gen)` integers so it passes `zest.core.type_wall` without
/// special-case compiler allowlists or exposed raw pointers.
pub const Build = struct {
    id: u32 = 0,
    gen: u32 = 0,

    /// Canonical invalid sentinel.
    pub const invalid: Build = .{};

    /// Wraps an upstream `*std.Build` inside a handle-based `std.zest.Build` facade
    /// backed by `std.heap.page_allocator`. Caller must pair with `defer zest_b.deinit();`.
    pub fn wrap(raw_b: *std.Build) Build {
        return wrapWithAllocator(raw_b, std.heap.page_allocator);
    }

    /// Wraps an upstream `*std.Build` using `gpa` for the internal handle tables.
    /// Useful in tests with `std.testing.allocator` to verify zero leaks.
    ///
    /// Uses a process-wide monotonic generation counter (`next_builder_gen`) that
    /// survives `registry` teardown when `live_count` drops to zero, guaranteeing
    /// stale handles from destroyed builders can never alias new builders.
    pub fn wrapWithAllocator(raw_b: *std.Build, gpa: Allocator) Build {
        const entry = gpa.create(BuilderEntry) catch @panic("std.zest.Build: OOM allocating builder entry");
        entry.* = .{
            .raw = raw_b,
            .gpa = gpa,
        };
        registry_lock.lock();
        defer registry_lock.unlock();

        const gen = nextBuilderGen();
        const id = registry.insertWithGen(registry_allocator, entry, gen) catch |err| {
            gpa.destroy(entry);
            std.debug.panic("std.zest.Build: failed registering builder: {t}", .{err});
        };
        return .{ .id = id, .gen = gen };
    }

    /// Releases this builder handle and frees all per-builder handle tables,
    /// invalidating every `Target`, `ModuleHandle`, `CompileHandle`, `RunHandle`,
    /// and `StepHandle` issued by this `Build`.
    pub fn deinit(self: *Build) void {
        var entry_opt: ?*BuilderEntry = null;
        {
            registry_lock.lock();
            defer registry_lock.unlock();
            if (registry.take(self.id, self.gen)) |entry| {
                entry_opt = entry;
                if (registry.live_count == 0) {
                    registry.deinit(registry_allocator);
                }
            }
        }
        if (entry_opt) |entry| {
            const gpa = entry.gpa;
            entry.deinit();
            gpa.destroy(entry);
        }
        self.* = .invalid;
    }

    /// Returns `true` iff this handle references a live registered builder.
    pub fn isValid(self: *const Build) bool {
        registry_lock.lock();
        defer registry_lock.unlock();
        return lookupBuilderLocked(self.id, self.gen) != null;
    }

    /// Exposes the standard `-Dtarget` build option and returns an opaque handle
    /// to the resolved target.
    pub fn standardTargetOptions(self: *Build) Target {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const resolved = entry.raw.standardTargetOptions(.{});
        const slot = entry.targets.insert(entry.gpa, resolved) catch @panic("std.zest.Build: OOM registering target");
        return .{
            .builder_id = self.id,
            .builder_gen = self.gen,
            .id = slot.id,
            .gen = slot.gen,
        };
    }

    /// Exposes the standard `-Doptimize` / `--release` build option.
    pub fn standardOptimizeOption(self: *Build) OptimizeMode {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        return entry.raw.standardOptimizeOption(.{});
    }

    /// Creates a public module exported to dependents under `name` and returns its handle.
    /// Defaults to `.mode = .core_zest` (`.zest = true`).
    ///
    /// Accepts `ModuleOptions` or an anonymous struct literal with an optional tuple
    /// or slice `.imports = &.{.{ .name = "...", .module = mod }}` (unrolled at comptime
    /// for tuples/arrays or looped at runtime for slices into `ModuleHandle.addImport`).
    pub inline fn addModule(self: *Build, name: []const u8, opts: anytype) ModuleHandle {
        const mod_opts = comptimeValidateAndLowerModuleOptions(opts);
        const mod = self.addModuleCore(name, mod_opts);
        if (comptime @hasField(@TypeOf(opts), "imports")) {
            if (comptime isTupleOrArray(@TypeOf(opts.imports))) {
                inline for (opts.imports) |imp| {
                    mod.addImport(imp.name, imp.module);
                }
            } else {
                for (opts.imports) |imp| {
                    mod.addImport(imp.name, imp.module);
                }
            }
        }
        return mod;
    }

    /// Creates a private module for use within the current package and returns its handle.
    /// Defaults to `.mode = .core_zest` (`.zest = true`).
    ///
    /// Accepts `ModuleOptions` or an anonymous struct literal with an optional tuple
    /// or slice `.imports = &.{.{ .name = "...", .module = mod }}` (unrolled at comptime
    /// for tuples/arrays or looped at runtime for slices into `ModuleHandle.addImport`).
    pub inline fn createModule(self: *Build, opts: anytype) ModuleHandle {
        const mod_opts = comptimeValidateAndLowerModuleOptions(opts);
        const mod = self.createModuleCore(mod_opts);
        if (comptime @hasField(@TypeOf(opts), "imports")) {
            if (comptime isTupleOrArray(@TypeOf(opts.imports))) {
                inline for (opts.imports) |imp| {
                    mod.addImport(imp.name, imp.module);
                }
            } else {
                for (opts.imports) |imp| {
                    mod.addImport(imp.name, imp.module);
                }
            }
        }
        return mod;
    }

    fn addModuleCore(self: *Build, name: []const u8, opts: ModuleOptions) ModuleHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const create_opts = self.lowerModuleOptions(entry, opts);
        const mod = entry.raw.addModule(name, create_opts);
        return self.registerModule(entry, mod);
    }

    fn createModuleCore(self: *Build, opts: ModuleOptions) ModuleHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const create_opts = self.lowerModuleOptions(entry, opts);
        const mod = entry.raw.createModule(create_opts);
        return self.registerModule(entry, mod);
    }

    /// Adds an executable compile step rooted at `opts.root_module`.
    pub fn addExecutable(self: *Build, opts: ExecutableOptions) CompileHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const root_mod = self.resolveModuleInEntry(entry, opts.root_module);
        const exe = entry.raw.addExecutable(.{
            .name = opts.name,
            .root_module = root_mod,
        });
        return self.registerCompile(entry, exe);
    }

    /// Adds a unit test compile step rooted at `opts.root_module`.
    ///
    /// Accepts `TestOptions` or an anonymous struct literal with an optional tuple
    /// or slice `.filters = &.{ "pattern" }` (lowered into `CompileHandle.addFilter`
    /// so Core Zest never forms a forbidden `[]const []const u8` slice).
    pub inline fn addTest(self: *Build, opts: anytype) CompileHandle {
        const test_opts = comptimeValidateAndLowerTestOptions(opts);
        const handle = self.addTestCore(test_opts);
        if (comptime @hasField(@TypeOf(opts), "filters")) {
            if (comptime isTupleOrArray(@TypeOf(opts.filters))) {
                inline for (opts.filters) |f| {
                    handle.addFilter(f);
                }
            } else {
                for (opts.filters) |f| {
                    handle.addFilter(f);
                }
            }
        }
        return handle;
    }

    fn addTestCore(self: *Build, opts: TestOptions) CompileHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const root_mod = self.resolveModuleInEntry(entry, opts.root_module);
        const t = entry.raw.addTest(.{
            .name = opts.name,
            .root_module = root_mod,
        });
        return self.registerCompile(entry, t);
    }

    /// Installs `artifact` into the default install prefix as a dependency of `getInstallStep()`.
    pub fn installArtifact(self: *Build, artifact: CompileHandle) void {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const compile = self.resolveCompileInEntry(entry, artifact);
        entry.raw.installArtifact(compile);
    }

    /// Creates a run step for `compile` (executable or test binary) and returns its handle.
    pub fn addRunArtifact(self: *Build, compile: CompileHandle) RunHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const raw_compile = self.resolveCompileInEntry(entry, compile);
        const raw_run = entry.raw.addRunArtifact(raw_compile);
        const step_handle = self.registerStep(entry, &raw_run.step);
        const slot = entry.runs.insert(entry.gpa, .{
            .raw = raw_run,
            .step_handle = step_handle,
        }) catch @panic("std.zest.Build: OOM registering run step");
        return .{
            .builder_id = self.id,
            .builder_gen = self.gen,
            .id = slot.id,
            .gen = slot.gen,
        };
    }

    /// Creates a new top-level named build step (`zest build <name>`), exposed in
    /// `--help`. Panics if a top-level step with `name` already exists.
    pub fn step(self: *Build, name: []const u8, description: []const u8) StepHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        const raw_step = entry.raw.step(name, description);
        return self.registerStep(entry, raw_step);
    }

    /// Returns a handle to the default install step, caching the handle for repeated calls.
    pub fn getInstallStep(self: *Build) StepHandle {
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = self.requireEntryLocked();
        if (entry.install_step_handle) |cached| return cached;
        const h = self.registerStep(entry, entry.raw.getInstallStep());
        entry.install_step_handle = h;
        return h;
    }

    /// Substrate helper: resolves a `Target` handle belonging to `self`, or returns `null`.
    pub fn tryResolveTarget(self: *const Build, h: Target) ?std.Build.ResolvedTarget {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) return null;
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.id, self.gen) orelse return null;
        const ptr = entry.targets.get(h.id, h.gen) orelse return null;
        return ptr.*;
    }

    /// Substrate helper: resolves a `ModuleHandle` belonging to `self`, or returns `null`.
    pub fn tryResolveModule(self: *const Build, h: ModuleHandle) ?*std.Build.Module {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) return null;
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.id, self.gen) orelse return null;
        const ptr = entry.modules.get(h.id, h.gen) orelse return null;
        return ptr.*;
    }

    /// Substrate helper: resolves a `CompileHandle` belonging to `self`, or returns `null`.
    pub fn tryResolveCompile(self: *const Build, h: CompileHandle) ?*std.Build.Step.Compile {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) return null;
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.id, self.gen) orelse return null;
        const ptr = entry.compiles.get(h.id, h.gen) orelse return null;
        return ptr.raw;
    }

    /// Substrate helper: resolves a `RunHandle` belonging to `self`, or returns `null`.
    pub fn tryResolveRun(self: *const Build, h: RunHandle) ?*std.Build.Step.Run {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) return null;
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.id, self.gen) orelse return null;
        const ptr = entry.runs.get(h.id, h.gen) orelse return null;
        return ptr.raw;
    }

    /// Substrate helper: resolves a `StepHandle` belonging to `self`, or returns `null`.
    pub fn tryResolveStep(self: *const Build, h: StepHandle) ?*std.Build.Step {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) return null;
        registry_lock.lock();
        defer registry_lock.unlock();
        const entry = lookupBuilderLocked(self.id, self.gen) orelse return null;
        const ptr = entry.steps.get(h.id, h.gen) orelse return null;
        return ptr.*;
    }

    fn matchesBuilder(self: *const Build, builder_id: u32, builder_gen: u32) bool {
        return self.gen != 0 and self.id == builder_id and self.gen == builder_gen;
    }

    /// Caller must hold `registry_lock` for the full duration `*BuilderEntry` is used.
    fn requireEntryLocked(self: *const Build) *BuilderEntry {
        return lookupBuilderLocked(self.id, self.gen) orelse
            @panic("std.zest.Build: invalid or stale Build handle");
    }

    fn lowerModuleOptions(self: *const Build, entry: *BuilderEntry, opts: ModuleOptions) std.Build.Module.CreateOptions {
        const resolved_target: ?std.Build.ResolvedTarget = if (opts.target) |t| blk: {
            if (!self.matchesBuilder(t.builder_id, t.builder_gen)) {
                @panic("std.zest.Build: Target handle belongs to a different builder");
            }
            const ptr = entry.targets.get(t.id, t.gen) orelse
                @panic("std.zest.Build: invalid or stale Target handle");
            break :blk ptr.*;
        } else null;

        return .{
            .root_source_file = entry.raw.path(opts.root_source_file),
            .target = resolved_target,
            .optimize = opts.optimize,
            // Map `false` to `null` so upstream does not forbid libc when dependencies require it.
            .link_libc = if (opts.link_libc) true else null,
            .zest = switch (opts.mode) {
                .core_zest => true,
                .zig_unsafe => false,
            },
        };
    }

    fn resolveModuleInEntry(self: *const Build, entry: *BuilderEntry, h: ModuleHandle) *std.Build.Module {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) {
            @panic("std.zest.Build: ModuleHandle belongs to a different builder");
        }
        const ptr = entry.modules.get(h.id, h.gen) orelse
            @panic("std.zest.Build: invalid or stale ModuleHandle");
        return ptr.*;
    }

    fn resolveCompileInEntry(self: *const Build, entry: *BuilderEntry, h: CompileHandle) *std.Build.Step.Compile {
        if (!self.matchesBuilder(h.builder_id, h.builder_gen)) {
            @panic("std.zest.Build: CompileHandle belongs to a different builder");
        }
        const ptr = entry.compiles.get(h.id, h.gen) orelse
            @panic("std.zest.Build: invalid or stale CompileHandle");
        return ptr.raw;
    }

    fn registerModule(self: *const Build, entry: *BuilderEntry, mod: *std.Build.Module) ModuleHandle {
        const slot = entry.modules.insert(entry.gpa, mod) catch @panic("std.zest.Build: OOM registering module");
        return .{
            .builder_id = self.id,
            .builder_gen = self.gen,
            .id = slot.id,
            .gen = slot.gen,
        };
    }

    fn registerCompile(self: *const Build, entry: *BuilderEntry, compile: *std.Build.Step.Compile) CompileHandle {
        const step_handle = self.registerStep(entry, &compile.step);
        const slot = entry.compiles.insert(entry.gpa, .{
            .raw = compile,
            .step_handle = step_handle,
        }) catch @panic("std.zest.Build: OOM registering compile step");
        return .{
            .builder_id = self.id,
            .builder_gen = self.gen,
            .id = slot.id,
            .gen = slot.gen,
        };
    }

    fn registerStep(self: *const Build, entry: *BuilderEntry, raw_step: *std.Build.Step) StepHandle {
        const slot = entry.steps.insert(entry.gpa, raw_step) catch @panic("std.zest.Build: OOM registering step");
        return .{
            .builder_id = self.id,
            .builder_gen = self.gen,
            .id = slot.id,
            .gen = slot.gen,
        };
    }
};

const CompileEntry = struct {
    raw: *std.Build.Step.Compile,
    step_handle: StepHandle,
};

const RunEntry = struct {
    raw: *std.Build.Step.Run,
    step_handle: StepHandle,
};

const BuilderEntry = struct {
    raw: *std.Build,
    gpa: Allocator,
    targets: HandleTable(std.Build.ResolvedTarget) = .empty,
    modules: HandleTable(*std.Build.Module) = .empty,
    compiles: HandleTable(CompileEntry) = .empty,
    runs: HandleTable(RunEntry) = .empty,
    steps: HandleTable(*std.Build.Step) = .empty,
    install_step_handle: ?StepHandle = null,

    fn deinit(self: *BuilderEntry) void {
        self.targets.deinit(self.gpa);
        self.modules.deinit(self.gpa);
        self.compiles.deinit(self.gpa);
        self.runs.deinit(self.gpa);
        self.steps.deinit(self.gpa);
        self.install_step_handle = null;
    }
};

/// Minimal generational slot table backing opaque handles inside the substrate.
///
/// Generation `0` is reserved for invalid/retired slots; live slots always have
/// `gen >= 1`. Freed slots are pushed onto `free_head` with incremented generation
/// and permanently retired if `gen` reaches `maxInt(u32)` so ABA aliasing cannot occur.
fn HandleTable(comptime T: type) type {
    return struct {
        const Self = @This();

        const SlotId = struct {
            id: u32,
            gen: u32,
        };

        const Slot = struct {
            gen: u32 = 1,
            occupied: bool = false,
            next_free: ?u32 = null,
            value: ?T = null,
        };

        slots: std.ArrayListUnmanaged(Slot) = .empty,
        free_head: ?u32 = null,
        live_count: usize = 0,

        const empty: Self = .{};

        fn deinit(self: *Self, gpa: Allocator) void {
            self.slots.deinit(gpa);
            self.* = .empty;
        }

        fn insert(self: *Self, gpa: Allocator, value: T) Allocator.Error!SlotId {
            if (self.free_head) |idx| {
                assert(idx < self.slots.items.len);
                const slot = &self.slots.items[idx];
                assert(!slot.occupied);
                assert(slot.gen >= 1);
                self.free_head = slot.next_free;
                slot.next_free = null;
                slot.occupied = true;
                slot.value = value;
                self.live_count += 1;
                return .{ .id = idx, .gen = slot.gen };
            }

            if (self.slots.items.len >= std.math.maxInt(u32)) return error.OutOfMemory;
            const idx: u32 = @intCast(self.slots.items.len);
            try self.slots.append(gpa, .{
                .gen = 1,
                .occupied = true,
                .next_free = null,
                .value = value,
            });
            self.live_count += 1;
            return .{ .id = idx, .gen = 1 };
        }

        /// Inserts `value` stamped with caller-supplied monotonic generation `gen`.
        /// Used by the global builder registry so generations never reset when the
        /// slot table is freed at `live_count == 0`.
        fn insertWithGen(self: *Self, gpa: Allocator, value: T, gen: u32) Allocator.Error!u32 {
            assert(gen != 0);
            if (self.free_head) |idx| {
                assert(idx < self.slots.items.len);
                const slot = &self.slots.items[idx];
                assert(!slot.occupied);
                self.free_head = slot.next_free;
                slot.next_free = null;
                slot.gen = gen;
                slot.occupied = true;
                slot.value = value;
                self.live_count += 1;
                return idx;
            }

            if (self.slots.items.len >= std.math.maxInt(u32)) return error.OutOfMemory;
            const idx: u32 = @intCast(self.slots.items.len);
            try self.slots.append(gpa, .{
                .gen = gen,
                .occupied = true,
                .next_free = null,
                .value = value,
            });
            self.live_count += 1;
            return idx;
        }

        fn get(self: *Self, id: u32, gen: u32) ?*T {
            if (gen == 0) return null;
            if (id >= self.slots.items.len) return null;
            const slot = &self.slots.items[id];
            if (!slot.occupied or slot.gen != gen) return null;
            return if (slot.value) |*val| val else null;
        }

        fn take(self: *Self, id: u32, gen: u32) ?T {
            if (gen == 0) return null;
            if (id >= self.slots.items.len) return null;
            const slot = &self.slots.items[id];
            if (!slot.occupied or slot.gen != gen) return null;
            const val = slot.value orelse return null;
            slot.occupied = false;
            slot.value = null;
            self.live_count -= 1;
            if (slot.gen == std.math.maxInt(u32)) {
                slot.gen = 0;
                slot.next_free = null;
            } else {
                slot.gen += 1;
                slot.next_free = self.free_head;
                self.free_head = id;
            }
            return val;
        }
    };
}

/// Returns `true` for comptime-indexed tuples and arrays (including single-item
/// pointers to them such as `&.{ a, b }`), and `false` for runtime slices.
fn isTupleOrArray(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .array => true,
        .@"struct" => |s| s.is_tuple,
        .pointer => |p| p.size == .one and isTupleOrArray(p.child),
        else => false,
    };
}

/// Lightweight spinlock guarding the global builder registry.
/// Compiles to a zero-cost no-op under `-fsingle-threaded` (`configurer.zig`).
const RegistryLock = struct {
    locked: if (builtin.single_threaded) void else std.atomic.Value(bool) =
        if (builtin.single_threaded) {} else .init(false),

    fn lock(self: *RegistryLock) void {
        if (comptime builtin.single_threaded) return;
        while (self.locked.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *RegistryLock) void {
        if (comptime builtin.single_threaded) return;
        self.locked.store(false, .release);
    }
};

const registry_allocator: Allocator = std.heap.page_allocator;
var registry_lock: RegistryLock = .{};
var registry: HandleTable(*BuilderEntry) = .empty;
/// Monotonic builder generation counter; never reset when `registry.deinit()` runs
/// so stale handles from drained builders can never alias newly wrapped builders.
var next_builder_gen: u32 = 1;

fn nextBuilderGen() u32 {
    if (next_builder_gen == std.math.maxInt(u32)) {
        @panic("std.zest.Build: builder generation counter exhausted");
    }
    const gen = next_builder_gen;
    next_builder_gen += 1;
    return gen;
}

/// Locking invariant: callers MUST hold `registry_lock` from before calling
/// `lookupBuilderLocked` until after they finish reading or mutating the
/// returned `*BuilderEntry` (and any `entry.targets`/`modules`/`compiles`/`runs`/`steps`
/// slot inside it). `Build.deinit()` removes the slot under `registry_lock` and
/// destroys the heap-allocated `BuilderEntry` only after releasing the lock,
/// so no `*BuilderEntry` can ever be freed while another thread holds `registry_lock`.
fn lookupBuilderLocked(id: u32, gen: u32) ?*BuilderEntry {
    const ptr = registry.get(id, gen) orelse return null;
    return ptr.*;
}

fn comptimeValidateAndLowerModuleOptions(opts: anytype) ModuleOptions {
    const T = @TypeOf(opts);
    if (T == ModuleOptions) return opts;
    const info = @typeInfo(T);
    if (info != .@"struct") {
        @compileError("std.zest.Build: expected ModuleOptions struct literal");
    }
    comptime {
        for (info.@"struct".field_names) |fname| {
            if (!std.mem.eql(u8, fname, "root_source_file") and
                !std.mem.eql(u8, fname, "target") and
                !std.mem.eql(u8, fname, "optimize") and
                !std.mem.eql(u8, fname, "mode") and
                !std.mem.eql(u8, fname, "imports") and
                !std.mem.eql(u8, fname, "link_libc"))
            {
                @compileError("std.zest.Build: unknown ModuleOptions field '" ++ fname ++ "'");
            }
        }
    }
    return .{
        .root_source_file = opts.root_source_file,
        .target = if (comptime @hasField(T, "target")) opts.target else null,
        .optimize = if (comptime @hasField(T, "optimize")) opts.optimize else null,
        .mode = if (comptime @hasField(T, "mode")) opts.mode else .core_zest,
        .link_libc = if (comptime @hasField(T, "link_libc")) opts.link_libc else false,
    };
}

fn comptimeValidateAndLowerTestOptions(opts: anytype) TestOptions {
    const T = @TypeOf(opts);
    if (T == TestOptions) return opts;
    const info = @typeInfo(T);
    if (info != .@"struct") {
        @compileError("std.zest.Build: expected TestOptions struct literal");
    }
    comptime {
        for (info.@"struct".field_names) |fname| {
            if (!std.mem.eql(u8, fname, "name") and
                !std.mem.eql(u8, fname, "root_module") and
                !std.mem.eql(u8, fname, "filters"))
            {
                @compileError("std.zest.Build: unknown TestOptions field '" ++ fname ++ "'");
            }
        }
    }
    return .{
        .name = if (comptime @hasField(T, "name")) opts.name else "test",
        .root_module = opts.root_module,
    };
}

/// Caller must hold `registry_lock` for the full duration the returned `*Step.Run` is used.
fn resolveRunLockedOrPanic(h: RunHandle) *std.Build.Step.Run {
    const entry = lookupBuilderLocked(h.builder_id, h.builder_gen) orelse
        @panic("std.zest.Build: invalid or stale RunHandle builder");
    const r_entry = entry.runs.get(h.id, h.gen) orelse
        @panic("std.zest.Build: invalid or stale RunHandle");
    return r_entry.raw;
}

/// Validates a `RunHandle` under `registry_lock` (used when `addArgs` receives an empty tuple).
fn validateRunHandle(h: RunHandle) void {
    registry_lock.lock();
    defer registry_lock.unlock();
    _ = resolveRunLockedOrPanic(h);
}
