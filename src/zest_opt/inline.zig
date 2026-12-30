//! AIR-level small function inlining and inline cache management for ZestOpt.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");
const air_rewrite = @import("air_rewrite.zig");
const air_walk = @import("air_walk.zig");
const fold = @import("fold.zig");
const inline_cost = @import("inline_cost.zig");

// ============================================================================
// AIR-Level Small Function Inlining
// ============================================================================

pub const ExportLinkage = inline_cost.ExportLinkage;
pub const LoopContext = inline_cost.LoopContext;
pub const SiteHeat = inline_cost.SiteHeat;
pub const InlinePhase = inline_cost.InlinePhase;
pub const CAbiPolicy = inline_cost.CAbiPolicy;
pub const InlineDecision = inline_cost.InlineDecision;
pub const ArgFeatures = inline_cost.ArgFeatures;
pub const CallSiteFeatures = inline_cost.CallSiteFeatures;
pub const InlineOutcome = inline_cost.InlineOutcome;

const MAX_TINY_INLINE_INSTS = inline_cost.MAX_TINY_INLINE_INSTS;
const MAX_TINY_GUARDED_LOOP_INSTS = inline_cost.MAX_TINY_GUARDED_LOOP_INSTS;
const MAX_SMALL_CONST_ARG_LOOP_INSTS = inline_cost.MAX_SMALL_CONST_ARG_LOOP_INSTS;
const MAX_LOCAL_CONST_ARG_LOOP_INSTS = inline_cost.MAX_LOCAL_CONST_ARG_LOOP_INSTS;
const MAX_SMALL_CONST_ARG_LOOP_STACK_BYTES = inline_cost.MAX_SMALL_CONST_ARG_LOOP_STACK_BYTES;
const MAX_SMALL_CONST_ARG_LOOP_INLINES_PER_CALLER = inline_cost.MAX_SMALL_CONST_ARG_LOOP_INLINES_PER_CALLER;
const MAX_INLINE_INSTS = inline_cost.MAX_INLINE_INSTS;
const MAX_NONLEAF_MULTI_CALL_INSTS = inline_cost.MAX_NONLEAF_MULTI_CALL_INSTS;
const MAX_NONLEAF_MULTI_CALL_LOOP_INSTS = inline_cost.MAX_NONLEAF_MULTI_CALL_LOOP_INSTS;
const MAX_NONLEAF_CONST_ARG_INSTS = inline_cost.MAX_NONLEAF_CONST_ARG_INSTS;
const MAX_LOOP_ERR_INLINE_INSTS = inline_cost.MAX_LOOP_ERR_INLINE_INSTS;
const MAX_LOOP_INLINE_INSTS = inline_cost.MAX_LOOP_INLINE_INSTS;
const MAX_CONST_ARG_INLINE_INSTS = inline_cost.MAX_CONST_ARG_INLINE_INSTS;
const MAX_SAFE_CONST_ARG_HOT_INSTS = inline_cost.MAX_SAFE_CONST_ARG_HOT_INSTS;
const MAX_SINGLE_CALLER_INSTS = inline_cost.MAX_SINGLE_CALLER_INSTS;
const MAX_SINGLE_CALLER_NONLEAF_INSTS = inline_cost.MAX_SINGLE_CALLER_NONLEAF_INSTS;
const MAX_SINGLE_CALLER_NONLEAF_CALLS = inline_cost.MAX_SINGLE_CALLER_NONLEAF_CALLS;
const MAX_SINGLE_CALLER_LOOP_SROA_INSTS = inline_cost.MAX_SINGLE_CALLER_LOOP_SROA_INSTS;
const MAX_SINGLE_CALLER_LOOP_SROA_CALLS = inline_cost.MAX_SINGLE_CALLER_LOOP_SROA_CALLS;
const MAX_SINGLE_CALLER_DEPTH = inline_cost.MAX_SINGLE_CALLER_DEPTH;
const STACK_ALLOC_MIN_COUNT_BYTES = inline_cost.STACK_ALLOC_MIN_COUNT_BYTES;
const MAX_INLINE_STACK_FRAME_BYTES = inline_cost.MAX_INLINE_STACK_FRAME_BYTES;
const MAX_INLINE_STACK_FRAME_BYTES_UNCOND = inline_cost.MAX_INLINE_STACK_FRAME_BYTES_UNCOND;
const MAX_CUMULATIVE_INLINE_STACK_BYTES = inline_cost.MAX_CUMULATIVE_INLINE_STACK_BYTES;
const MAX_LEAF_CHECK_VISITS = inline_cost.MAX_LEAF_CHECK_VISITS;
const LARGE_SWITCH_CASES_THRESHOLD = inline_cost.LARGE_SWITCH_CASES_THRESHOLD;
const MAX_LEAF_FAST_PATH_NONLEAF_CALLS = inline_cost.MAX_LEAF_FAST_PATH_NONLEAF_CALLS;
const MAX_RAW_CONST_ARG_INSTS = inline_cost.MAX_RAW_CONST_ARG_INSTS;
pub const MAX_DEFERRED_AIR_BYTES = inline_cost.MAX_DEFERRED_AIR_BYTES;
const MAX_INLINE_DEPTH = inline_cost.MAX_INLINE_DEPTH;
const MAX_TINY_LEAF_EXTRA_DEPTH = inline_cost.MAX_TINY_LEAF_EXTRA_DEPTH;
const MAX_INLINE_GROWTH = inline_cost.MAX_INLINE_GROWTH;
const MAX_TINY_GROWTH = inline_cost.MAX_TINY_GROWTH;
const MAX_TRIVIAL_LEAF_INSTS = inline_cost.MAX_TRIVIAL_LEAF_INSTS;
const MAX_TRIVIAL_LEAF_INLINES = inline_cost.MAX_TRIVIAL_LEAF_INLINES;
const MAX_PREPARE_DEPTH = inline_cost.MAX_PREPARE_DEPTH;

const singleCallerSizeAndCallsAllowed = inline_cost.singleCallerSizeAndCallsAllowed;
const singleCallerLoopSroaAllowed = inline_cost.singleCallerLoopSroaAllowed;
const tinyGuardedLoopAllowed = inline_cost.tinyGuardedLoopAllowed;

threadlocal var prepare_depth: u32 = 0;

pub const CachedAir = struct {
    air: Air,
    /// Number of non-debug AIR instructions in `air` (excludes `dbg_*` which are stripped on inline).
    non_dbg_len: u32,
    /// Number of non-debug AIR instructions outside cold/unlikely/unreachable arms.
    /// Allows const-scalar / const-length-slice specialization (e.g. `Wyhash.hash` in
    /// `ReleaseSafe`) without relaxing general/local-alloc inlining budgets.
    hot_non_dbg_len: u32,
    /// Number of arguments at a `.call` site (`fn_info.param_types.len`, including OPV params).
    call_arg_count: u32,
    /// For each `.arg` instruction in `air` (non-OPV params in order), its index into `call.args`.
    arg_param_indices: []u32,
    /// Expected type for each `.arg` instruction in `air` (parallel to `arg_param_indices`).
    arg_types: []InternPool.Index,
    ret_ty: InternPool.Index,
    /// If `ret_ty` is a one-possible-value type (e.g. `void`, `struct {}`), that interned value.
    ret_opv: ?InternPool.Index,
    /// True if the callee contains any indirect call (e.g. `Allocator.vtable.alloc`/`free`).
    has_indirect_call: bool,
    /// True if the callee contains any call or bulk memory op (direct, indirect, memcpy/memmove/memset).
    has_any_call: bool,
    /// True if the callee contains any non-noreturn call or bulk memory op in a non-cold path.
    has_hot_call: bool,
    /// True if the callee contains any non-cold bulk memory op (`.memcpy`/`.memmove`/`.memset*`),
    /// non-`.call` direct call (`.call_never_tail`/`.call_never_inline`), or non-`.func` (extern/ptr)
    /// call returning non-`noreturn`. Such calls cannot inline away into pure-leaf code.
    has_noninlineable_hot_call: bool,
    /// True if the callee contains a `switch_br`/`loop_switch_br` with at least
    /// `LARGE_SWITCH_CASES_THRESHOLD` cases (prevents large jump-table switches from
    /// masquerading as tiny/trivial helpers in cold paths).
    has_large_switch: bool,
    /// Number of non-noreturn calls and bulk memory ops in non-cold paths (saturating).
    /// Distinguishes single-call wrappers from heavy multi-call helpers and orchestrators.
    hot_call_count: u16,
    /// Aggregate byte size of all reachable `.alloc` and `.ret_ptr` pointees in the callee
    /// (saturating at `maxInt(u32)`). Checked before inlining so large callee stack buffers
    /// are never hoisted into a caller's prologue.
    stack_frame_bytes: u32,
    /// True if the callee contains any loop (`.loop` or `.loop_switch_br`).
    has_loop: bool,
    /// True if `ret_ty` is an error union (e.g. `Allocator.Error!void`).
    is_error_union_ret: bool,
    /// Owning `Nav` of this callee, checked against `InlineCache.exported_navs` for
    /// ELF symbol-interposition safety before inlining C-ABI callees.
    owner_nav: InternPool.Nav.Index,
    /// True if the callee uses a non-`.auto` C calling convention.
    is_c_cc: bool,
    /// True if the callee was compiled with PIC, `--rdynamic`, or as part of a dynamic
    /// library, where exported strong C-ABI symbols may be interposed or replaced at
    /// link/load time.
    is_pic_or_dyn: bool,
    /// True if the callee contains `.atomic_rmw`, `.cmpxchg_strong`, or `.cmpxchg_weak`.
    /// Used only for `ZEST_INLINE_STATS` reporting.
    has_atomic: bool,
    /// Deduplicated direct callees invoked in non-cold paths of this function.
    direct_callees: []InternPool.Index,

    fn deinit(self: *CachedAir, gpa: Allocator) void {
        self.air.deinit(gpa);
        gpa.free(self.arg_param_indices);
        gpa.free(self.arg_types);
        gpa.free(self.direct_callees);
        gpa.destroy(self);
    }
};

pub const CacheEntry = union(enum) {
    inlineable: *const CachedAir,
    /// Non-inlineable callee that contains an indirect call or `@returnAddress()`
    /// (e.g. `std.mem.Allocator.alignedAlloc`, `free`, `remap`).
    opaque_alloc,
    not_inlineable,
};

pub const DeferredCodegen = struct {
    func_index: InternPool.Index,
    air: Air,
};

/// Result of a single mutex-protected `InlineCache.lookupForInline` query combining the
/// immutable cached callee AIR with its current export linkage and single-caller status.
pub const InlineLookup = struct {
    cached: *const CachedAir,
    export_linkage: ?ExportLinkage,
    is_single_caller: bool,
};

/// Returns true when exported strong C-ABI symbols may be replaced or interposed
/// by another translation unit or shared object at link or load time.
/// Non-PIC `.Obj` builds allow inlining same-TU strong exports (matching GCC/LLVM
/// semantics); weak exports remain unconditionally non-inlined across all modes.
fn isInterposableBuild(zcu: *const Zcu, mod_pic: bool) bool {
    return mod_pic or
        zcu.comp.config.rdynamic or
        (zcu.comp.config.output_mode == .Lib and zcu.comp.config.link_mode == .dynamic);
}

pub const InlineCache = struct {
    mutex: std.Io.Mutex,
    entries: std.AutoHashMapUnmanaged(InternPool.Index, CacheEntry),
    /// Per-function bitmask (bits 0..31) of AIR `.arg` indices proven `nocapture`
    /// (address never stored to memory, returned, cast to int, or passed to a capturing call).
    param_nocapture: std.AutoHashMapUnmanaged(InternPool.Nav.Index, u32),
    all_allocs: std.ArrayListUnmanaged(*CachedAir),
    /// Functions analyzed while `zcu.analysis_in_progress` was non-empty (e.g. inferred error set
    /// functions triggered mid-Sema) or buffered for whole-TU static single-caller analysis.
    /// Their inline-cache preparation & codegen dispatch is deferred until flushed on the Sema thread.
    deferred_codegen: std.ArrayListUnmanaged(DeferredCodegen),
    /// Snapshot of exported `Nav` indices and their linkage synced on the Sema thread
    /// from `zcu.*_exports` and read by codegen workers under `mutex`. Prevents data races
    /// and enforces link/load-time interposition safety (weak exports are never inlined;
    /// strong exports are skipped under interposable builds).
    exported_navs: std.AutoHashMapUnmanaged(InternPool.Nav.Index, ExportLinkage),
    /// Tracks whether `exported_navs` has been synced against `zcu.exports_gen`.
    /// Accessed exclusively on the Sema thread.
    synced_exports: bool,
    last_exports_gen: u64,
    /// Functions proven to have at most one direct call site in a complete non-incremental
    /// TU batch and not exported. Protected by `mutex`. Out-of-line copies are never removed,
    /// so indirect callers via function pointers remain valid.
    single_callers: std.AutoHashMapUnmanaged(InternPool.Index, void),
    /// Set once `analyzeBatchForSingleCallers` has analyzed the full TU batch so any
    /// follow-up mini-batch triggered by `prepareInlineCache` does not overwrite the map.
    /// Accessed exclusively on the Sema thread.
    single_caller_analyzed: bool,
    /// Estimated total bytes of AIR currently buffered in `deferred_codegen`.
    /// Accessed exclusively on the Sema thread.
    deferred_air_bytes: usize,
    /// Set if any non-debug function bypassed the TU buffer, triggered an early flush
    /// (e.g. exceeding `MAX_DEFERRED_AIR_BYTES`), or if a `.debug` module function was
    /// analyzed on a non-incremental build. Disables both single-caller promotion and
    /// C-ABI inlining because late `comptime { @export(...); }` or `.debug` callers
    /// may no longer be visible before codegen starts.
    saw_partial_flush: std.atomic.Value(bool),

    pub const empty: InlineCache = .{
        .mutex = .init,
        .entries = .empty,
        .param_nocapture = .empty,
        .all_allocs = .empty,
        .deferred_codegen = .empty,
        .exported_navs = .empty,
        .synced_exports = false,
        .last_exports_gen = 0,
        .single_callers = .empty,
        .single_caller_analyzed = false,
        .deferred_air_bytes = 0,
        .saw_partial_flush = .init(false),
    };

    pub fn deinit(self: *InlineCache, gpa: Allocator) void {
        for (self.all_allocs.items) |entry| {
            entry.deinit(gpa);
        }
        self.all_allocs.deinit(gpa);
        self.entries.deinit(gpa);
        self.param_nocapture.deinit(gpa);
        self.exported_navs.deinit(gpa);
        self.single_callers.deinit(gpa);
        for (self.deferred_codegen.items) |*entry| {
            entry.air.deinit(gpa);
        }
        self.deferred_codegen.deinit(gpa);
    }

    /// Refreshes the thread-safe snapshot of exported `Nav` indices from ZCU's export tables.
    /// Must be called on the Sema thread (which exclusively mutates `zcu.*_exports` and
    /// `zcu.exports_gen`). Swaps the rebuilt map into `self.exported_navs` under `self.mutex`
    /// so background codegen workers never observe partial updates or touch ZCU's mutable maps.
    pub fn syncExportedNavs(self: *InlineCache, zcu: *Zcu) Allocator.Error!void {
        const gen = zcu.exports_gen;
        if (self.synced_exports and self.last_exports_gen == gen) return;

        const io = zcu.comp.io;
        const gpa = zcu.gpa;
        const single_len = zcu.single_exports.count();
        const multi_len = zcu.multi_exports.count();
        const all_len = zcu.all_exports.items.len;

        var fresh: std.AutoHashMapUnmanaged(InternPool.Nav.Index, ExportLinkage) = .empty;
        errdefer fresh.deinit(gpa);
        const cap: u32 = @intCast(@min(single_len +| multi_len, all_len));
        try fresh.ensureTotalCapacity(gpa, cap);

        for (zcu.single_exports.values()) |exp_idx| {
            const exp = exp_idx.ptr(zcu);
            switch (exp.exported) {
                .nav => |nav| {
                    const linkage: ExportLinkage = switch (exp.opts.linkage) {
                        .strong => .strong,
                        .weak => .weak,
                    };
                    const gop = try fresh.getOrPut(gpa, nav);
                    if (!gop.found_existing or linkage == .weak) gop.value_ptr.* = linkage;
                },
                .uav => {},
            }
        }
        for (zcu.multi_exports.values()) |info| {
            for (zcu.all_exports.items[info.index..][0..info.len]) |exp| {
                switch (exp.exported) {
                    .nav => |nav| {
                        const linkage: ExportLinkage = switch (exp.opts.linkage) {
                            .strong => .strong,
                            .weak => .weak,
                        };
                        const gop = try fresh.getOrPut(gpa, nav);
                        if (!gop.found_existing or linkage == .weak) gop.value_ptr.* = linkage;
                    },
                    .uav => {},
                }
            }
        }

        var old: std.AutoHashMapUnmanaged(InternPool.Nav.Index, ExportLinkage) = undefined;
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            old = self.exported_navs;
            self.exported_navs = fresh;
        }
        old.deinit(gpa);
        self.synced_exports = true;
        self.last_exports_gen = gen;
    }

    /// Records that this compilation observed a partial flush, unbuffered function, or
    /// late-discovered batch, invalidating whole-TU single-caller and late-export completeness.
    /// Clears `single_callers` under `mutex` so workers can never observe stale entries.
    pub fn markPartialFlush(self: *InlineCache, io: std.Io, gpa: Allocator) void {
        self.saw_partial_flush.store(true, .release);
        var old: std.AutoHashMapUnmanaged(InternPool.Index, void) = undefined;
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            old = self.single_callers;
            self.single_callers = .empty;
        }
        old.deinit(gpa);
    }

    /// Thread-safe membership check against the Sema-synced `exported_navs` snapshot.
    /// Acquires `self.mutex` so callers never race with `syncExportedNavs` map swaps.
    pub fn isExportedNav(self: *InlineCache, io: std.Io, nav: InternPool.Nav.Index) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.exported_navs.contains(nav);
    }

    /// Thread-safe lookup of a `Nav`'s effective export linkage (`.strong`, `.weak`, or `null`).
    pub fn getExportLinkage(self: *InlineCache, io: std.Io, nav: InternPool.Nav.Index) ?ExportLinkage {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.exported_navs.get(nav);
    }

    /// Returns true iff `func_index` was proven to have a single non-exported direct caller
    /// across a complete non-incremental TU batch and no partial flush has invalidated it.
    pub fn isSingleCaller(self: *InlineCache, io: std.Io, func_index: InternPool.Index) bool {
        if (self.saw_partial_flush.load(.acquire)) return false;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.single_callers.contains(func_index);
    }

    /// Fetches cached callee AIR, export linkage, and single-caller status under a single
    /// mutex acquisition to avoid redundant lock traffic per candidate call site.
    pub fn lookupForInline(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?InlineLookup {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const entry = self.entries.get(func_index) orelse return null;
        const cached = switch (entry) {
            .inlineable => |c| c,
            .opaque_alloc, .not_inlineable => return null,
        };
        return .{
            .cached = cached,
            .export_linkage = self.exported_navs.get(cached.owner_nav),
            .is_single_caller = !self.saw_partial_flush.load(.acquire) and self.single_callers.contains(func_index),
        };
    }

    pub fn getParamNoCapture(self: *InlineCache, io: std.Io, nav: InternPool.Nav.Index) u32 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.param_nocapture.get(nav) orelse 0;
    }

    pub fn putParamNoCapture(self: *InlineCache, io: std.Io, gpa: Allocator, nav: InternPool.Nav.Index, mask: u32) Allocator.Error!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (mask == 0) {
            _ = self.param_nocapture.remove(nav);
        } else {
            try self.param_nocapture.put(gpa, nav, mask);
        }
    }

    pub fn contains(self: *InlineCache, io: std.Io, func_index: InternPool.Index) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.contains(func_index);
    }

    pub fn getEntry(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?CacheEntry {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.get(func_index);
    }

    pub fn get(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?*const CachedAir {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const entry = self.entries.get(func_index) orelse return null;
        return switch (entry) {
            .inlineable => |c| c,
            .opaque_alloc, .not_inlineable => null,
        };
    }

    pub fn put(self: *InlineCache, io: std.Io, gpa: Allocator, func_index: InternPool.Index, entry: CacheEntry) Allocator.Error!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        switch (entry) {
            .inlineable => |c| try self.all_allocs.append(gpa, @constCast(c)),
            .opaque_alloc, .not_inlineable => {},
        }
        try self.entries.put(gpa, func_index, entry);
    }
};

/// Caches `func_index`'s AIR in `zcu.zest_inline_cache` if eligible (Step 1 of `prepareInlineCache`).
/// Safe to call even while `zcu.analysis_in_progress` is non-empty.
pub fn cacheFuncAir(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    if (!zcu.zest_inline_cache.contains(io, func_index)) {
        const entry = try classifyAndCloneCalleeAir(pt, func_index, air);
        try zcu.zest_inline_cache.put(io, gpa, func_index, entry);
    }
}

fn collectLiveAirInsts(
    gpa: Allocator,
    air: *const Air,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        try out.append(gpa, inst);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => try collectLiveAirInsts(gpa, air, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectLiveAirInsts(gpa, air, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectLiveAirInsts(gpa, air, cb.then_body, out);
                try collectLiveAirInsts(gpa, air, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectLiveAirInsts(gpa, air, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectLiveAirInsts(gpa, air, eb, out);
            },
            .@"try", .try_cold => try collectLiveAirInsts(gpa, air, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectLiveAirInsts(gpa, air, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
}

/// Conservatively computes a 32-bit `nocapture` mask over AIR `.arg` indices (0..31).
/// Bit `k` is 1 ONLY if argument `k` (and every pointer derived from it) is never stored
/// into memory, returned, converted to an integer/bitcast, or passed to a call whose
/// corresponding parameter is not already proven `nocapture`.
fn computeParamNoCapture(zcu: *Zcu, air: *const Air) Allocator.Error!u32 {
    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const io = zcu.comp.io;
    const n = air.instructions.len;
    if (n == 0 or n > 4096) return 0;

    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);

    // Walk only live instructions reachable from `air.getMainBody()`, skipping any
    // dead/abandoned Sema slots whose union payload in `datas` may be undefined.
    var live_insts: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer live_insts.deinit(gpa);
    try live_insts.ensureTotalCapacity(gpa, n);
    try collectLiveAirInsts(gpa, air, air.getMainBody(), &live_insts);

    const isPtrLikeType = struct {
        fn check(z: *Zcu, ty: Type) bool {
            return switch (ty.zigTypeTag(z)) {
                .pointer => true,
                .optional => ty.optionalChild(z).zigTypeTag(z) == .pointer,
                else => false,
            };
        }
    }.check;

    // Identify local `.alloc` slots (plus direct pointer-to-pointer `.ptr_cast` aliases
    // like `*const *T` created by Sema) whose address never escapes and that are only ever
    // accessed via pointer-typed `.load`/`.atomic_load` and `.store`/`.store_safe`.
    // Storing a param pointer into such a local slot propagates `origin` through the slot
    // to every pointer `.load` from it instead of immediately capturing!
    const alloc_root = try gpa.alloc(u32, n);
    defer gpa.free(alloc_root);
    const no_root: u32 = std.math.maxInt(u32);
    @memset(alloc_root, no_root);
    for (live_insts.items) |inst| {
        const i = @backingInt(inst);
        switch (tags[i]) {
            .alloc => alloc_root[i] = i,
            .ptr_cast => {
                const dst_ty = datas[i].ty_op.ty;
                const valid_ptr_alias = fold.isPlainPtr(zcu, dst_ty) and
                    dst_ty.ptrSize(zcu) == .one and
                    isPtrLikeType(zcu, dst_ty.childType(zcu));
                if (valid_ptr_alias) {
                    if (datas[i].ty_op.operand.toIndexAllowNone()) |op_idx| {
                        alloc_root[i] = alloc_root[@backingInt(op_idx)];
                    }
                }
            },
            else => {},
        }
    }

    const alloc_escaped = try gpa.alloc(bool, n);
    defer gpa.free(alloc_escaped);
    @memset(alloc_escaped, false);
    {
        var air_copy = air.*;
        var esc_ctx: struct { root: []const u32, escaped: []bool } = .{
            .root = alloc_root,
            .escaped = alloc_escaped,
        };
        const markRef = struct {
            fn cb(c: *@TypeOf(esc_ctx), ref_ptr: *Air.Inst.Ref) void {
                if (ref_ptr.*.toIndexAllowNone()) |idx| {
                    const r = c.root[@backingInt(idx)];
                    if (r != std.math.maxInt(u32)) c.escaped[r] = true;
                }
            }
        }.cb;
        for (live_insts.items) |inst| {
            const i = @backingInt(inst);
            switch (tags[i]) {
                .dbg_var_ptr, .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_arg_inline => {},
                .ptr_cast => {
                    // Type-punning casts (e.g. `*const usize` of `&local`) escape the slot!
                    if (alloc_root[i] == no_root) {
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef);
                    }
                },
                .load => {
                    const load_ty = datas[i].ty_op.ty;
                    if (!isPtrLikeType(zcu, load_ty)) {
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef);
                    }
                },
                .atomic_load => {
                    const load_ty = air.typeOfIndex(inst, ip);
                    if (!isPtrLikeType(zcu, load_ty)) {
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef);
                    }
                },
                .store, .store_safe => {
                    if (datas[i].bin_op.rhs.toIndexAllowNone()) |r_idx| {
                        const r = alloc_root[@backingInt(r_idx)];
                        if (r != no_root) alloc_escaped[r] = true;
                    }
                },
                else => air_walk.forEachOperandAir(zcu, &air_copy, inst, &esc_ctx, markRef),
            }
        }
    }

    const origin = try gpa.alloc(u32, n);
    defer gpa.free(origin);
    @memset(origin, 0);

    var arg_count: u32 = 0;
    var all_args_mask: u32 = 0;
    for (air.getMainBody()) |inst| {
        const i = @backingInt(inst);
        if (tags[i] != .arg) break;
        const arg_ty = datas[i].arg.ty;
        if (!arg_ty.hasRuntimeBits(zcu)) continue;
        if (arg_count < 32) {
            const is_ptr_like = switch (arg_ty.zigTypeTag(zcu)) {
                .pointer => true,
                .optional => arg_ty.optionalChild(zcu).zigTypeTag(zcu) == .pointer,
                else => false,
            };
            if (is_ptr_like) {
                const bit: u32 = @as(u32, 1) << @intCast(arg_count);
                origin[i] = bit;
                all_args_mask |= bit;
            }
        }
        arg_count += 1;
    }
    if (all_args_mask == 0) return 0;

    const refMask = struct {
        inline fn get(orig: []const u32, ref: Air.Inst.Ref) u32 {
            if (ref.toIndexAllowNone()) |idx| return orig[@backingInt(idx)];
            return 0;
        }
    }.get;

    // Fixpoint propagation of pointer derivation masks (converges in 1-4 iterations).
    var round: usize = 0;
    var converged = false;
    while (round < 8) : (round += 1) {
        var changed = false;
        for (live_insts.items) |inst| {
            const i = @backingInt(inst);
            switch (tags[i]) {
                .store, .store_safe => {
                    if (datas[i].bin_op.lhs.toIndexAllowNone()) |lhs_idx| {
                        const root = alloc_root[@backingInt(lhs_idx)];
                        if (root != no_root and !alloc_escaped[root]) {
                            const rm = refMask(origin, datas[i].bin_op.rhs);
                            if ((origin[root] | rm) != origin[root]) {
                                origin[root] |= rm;
                                changed = true;
                            }
                        }
                    }
                    continue;
                },
                .br => {
                    const bi = @backingInt(datas[i].br.block_inst);
                    const bm = refMask(origin, datas[i].br.operand);
                    if ((origin[bi] | bm) != origin[bi]) {
                        origin[bi] |= bm;
                        changed = true;
                    }
                    continue;
                },
                else => {},
            }
            const m: u32 = switch (tags[i]) {
                .arg => origin[i],
                .load => blk_ld: {
                    if (datas[i].ty_op.operand.toIndexAllowNone()) |ptr_idx| {
                        const root = alloc_root[@backingInt(ptr_idx)];
                        if (root != no_root and !alloc_escaped[root]) break :blk_ld origin[root];
                    }
                    break :blk_ld 0;
                },
                .atomic_load => blk_ald: {
                    if (datas[i].atomic_load.ptr.toIndexAllowNone()) |ptr_idx| {
                        const root = alloc_root[@backingInt(ptr_idx)];
                        if (root != no_root and !alloc_escaped[root]) break :blk_ald origin[root];
                    }
                    break :blk_ald 0;
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .ptr_cast,
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_slice_ptr_ptr,
                .ptr_slice_len_ptr,
                .slice_ptr,
                .array_to_slice,
                .optional_payload,
                .wrap_optional,
                .unwrap_errunion_payload,
                => refMask(origin, datas[i].ty_op.operand),
                .@"try", .try_cold => refMask(origin, datas[i].pl_op.operand),
                .struct_field_ptr, .agg_field_val => refMask(origin, air.extraData(Air.StructField, datas[i].ty_pl.payload).data.struct_operand),
                .field_parent_ptr => refMask(origin, air.extraData(Air.FieldParentPtr, datas[i].ty_pl.payload).data.field_ptr),
                .ptr_add,
                .ptr_sub,
                .ptr_elem_ptr,
                .slice_elem_ptr,
                .slice,
                => refMask(origin, air.extraData(Air.Bin, datas[i].ty_pl.payload).data.lhs),
                .try_ptr, .try_ptr_cold => refMask(origin, air.unwrapTryPtr(@fromBackingInt(@as(u32, @intCast(i)))).error_union_ptr),
                else => 0,
            };
            if ((origin[i] | m) != origin[i]) {
                origin[i] |= m;
                changed = true;
            }
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    if (!converged) return 0;

    var captured: u32 = 0;
    for (live_insts.items) |inst| {
        const i = @backingInt(inst);
        switch (tags[i]) {
            .arg,
            .alloc,
            .ret_ptr,
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_val,
            .dbg_var_ptr,
            .dbg_arg_inline,
            .prefetch,
            .trap,
            .unreach,
            .breakpoint,
            .block,
            .dbg_inline_block,
            .loop,
            .repeat,
            .cond_br,
            .switch_br,
            .loop_switch_br,
            .err_return_trace,
            .set_err_return_trace,
            .save_err_return_trace_index,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            .field_parent_ptr,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .ptr_cast,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .unwrap_errunion_payload_ptr,
            .errunion_payload_ptr_set,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .slice_ptr,
            .slice_len,
            .array_to_slice,
            .optional_payload,
            .wrap_optional,
            .load,
            .atomic_load,
            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .unwrap_errunion_err,
            .unwrap_errunion_err_ptr,
            .try_ptr,
            .try_ptr_cold,
            .@"try",
            .try_cold,
            .unwrap_errunion_payload,
            .agg_field_val,
            .ptr_elem_val,
            .slice_elem_val,
            .memcpy,
            .memmove,
            => {},
            .cmp_eq,
            .cmp_eq_optimized,
            .cmp_neq,
            .cmp_neq_optimized,
            .cmp_lt,
            .cmp_lt_optimized,
            .cmp_lte,
            .cmp_lte_optimized,
            .cmp_gt,
            .cmp_gt_optimized,
            .cmp_gte,
            .cmp_gte_optimized,
            => {
                // Comparing pointers leaks their runtime address/identity (can synthesize an alias).
                captured |= refMask(origin, datas[i].bin_op.lhs) | refMask(origin, datas[i].bin_op.rhs);
            },
            .store,
            .store_safe,
            => {
                // Storing into a non-escaped local `.alloc` propagates origin to its loads
                // (handled in the fixpoint loop above) instead of immediately capturing!
                const is_local_slot = if (datas[i].bin_op.lhs.toIndexAllowNone()) |lhs_idx| blk_ls: {
                    const root = alloc_root[@backingInt(lhs_idx)];
                    break :blk_ls root != no_root and !alloc_escaped[root];
                } else false;
                if (!is_local_slot) {
                    captured |= refMask(origin, datas[i].bin_op.rhs);
                }
            },
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .memset,
            .memset_safe,
            .set_union_tag,
            => {
                // Destination pointer (lhs) does not capture; stored value (rhs) DOES capture!
                captured |= refMask(origin, datas[i].bin_op.rhs);
            },
            .slice => {
                // `len` is not a pointer; `ptr` was propagated into `origin[i]`, so only downstream uses decide capture.
                captured |= refMask(origin, air.extraData(Air.Bin, datas[i].ty_pl.payload).data.rhs);
            },
            .call, .call_never_tail, .call_never_inline => {
                const unwrapped = air.unwrapCall(inst);
                const direct_nav: ?InternPool.Nav.Index = if (unwrapped.callee.toInterned()) |c_ip| switch (ip.indexToKey(c_ip)) {
                    .func => |f| f.owner_nav,
                    .@"extern" => |e| e.owner_nav,
                    .ptr => |p| if (p.byte_offset == 0 and p.base_addr == .nav) p.base_addr.nav else null,
                    else => null,
                } else null;
                const callee_nc: u32 = if (direct_nav) |nav|
                    zcu.zest_inline_cache.getParamNoCapture(io, nav)
                else
                    0;
                // Only count runtime-sized args matching callee `.arg` indices.
                var rt_arg_idx: u32 = 0;
                for (unwrapped.args) |arg_ref| {
                    const arg_ty = air.typeOf(arg_ref, ip);
                    if (!arg_ty.hasRuntimeBits(zcu)) continue;
                    const am = refMask(origin, arg_ref);
                    if (am != 0) {
                        const is_nc = rt_arg_idx < 32 and ((callee_nc & (@as(u32, 1) << @intCast(rt_arg_idx))) != 0);
                        if (!is_nc) captured |= am;
                    }
                    rt_arg_idx += 1;
                }
            },
            .ret, .ret_safe, .ret_load => {
                captured |= refMask(origin, datas[i].un_op);
            },
            .br => {},
            .switch_dispatch => {
                captured |= refMask(origin, datas[i].br.operand);
            },
            .int_from_ptr, .bit_cast, .bit_cast_safe, .wrap_errunion_payload => {
                captured |= refMask(origin, datas[i].ty_op.operand);
            },
            .aggregate_init => {
                const ty_pl = datas[i].ty_pl;
                const agg_ty = ty_pl.ty;
                const count: usize = switch (agg_ty.zigTypeTag(zcu)) {
                    .@"struct" => agg_ty.structFieldCount(zcu),
                    .array => @intCast(agg_ty.arrayLen(zcu)),
                    .vector => @intCast(agg_ty.vectorLen(zcu)),
                    else => 0,
                };
                if (count > 0) {
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..count]);
                    for (elems) |e| captured |= refMask(origin, e);
                } else {
                    return 0;
                }
            },
            .union_init => {
                const extra = air.extraData(Air.UnionInit, datas[i].ty_pl.payload).data;
                captured |= refMask(origin, extra.init);
            },
            else => {
                // Non-pointer arithmetic/cast ops: capture any operand carrying param provenance
                // (prevents provenance drop via punned ints / ptr_from_int), and fail-closed on
                // any unrecognized opcode.
                switch (tags[i]) {
                    .add, .add_wrap, .add_safe, .add_optimized, .sub, .sub_wrap, .sub_safe, .sub_optimized, .mul, .mul_wrap, .mul_safe, .mul_optimized, .div_float, .div_float_optimized, .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_ceil, .div_ceil_optimized, .div_exact, .div_exact_optimized, .rem, .rem_optimized, .mod, .mod_optimized, .bit_and, .bit_or, .xor, .shl, .shl_exact, .shr, .shr_exact, .min, .max, .add_sat, .sub_sat, .mul_sat, .shl_sat, .not, .abs, .clz, .ctz, .popcount, .bit_reverse, .int_cast, .int_cast_safe, .trunc, .ptr_from_int, .float_from_int, .int_from_float, .int_from_float_optimized, .fpext, .fptrunc, .get_union_tag, .error_cast, .wrap_errunion_err, .neg, .neg_optimized, .sqrt, .byte_swap, .is_named_enum_value, .add_with_overflow, .sub_with_overflow, .mul_with_overflow, .shl_with_overflow, .reduce, .reduce_optimized => {
                        var air_copy = air.*;
                        var cap_ctx: struct { orig: []const u32, cap: *u32 } = .{
                            .orig = origin,
                            .cap = &captured,
                        };
                        const capRef = struct {
                            fn cb(c: *@TypeOf(cap_ctx), ref_ptr: *Air.Inst.Ref) void {
                                if (ref_ptr.*.toIndexAllowNone()) |idx| {
                                    c.cap.* |= c.orig[@backingInt(idx)];
                                }
                            }
                        }.cb;
                        air_walk.forEachOperandAir(zcu, &air_copy, inst, &cap_ctx, capRef);
                    },
                    else => return 0,
                }
            },
        }
    }

    return all_args_mask & ~captured;
}

/// Syncs exported `Nav`s for interposition safety and, on complete non-incremental
/// TU batches, identifies non-exported candidate callees invoked at a single direct
/// call site across the batch. Must run on the Sema thread before dispatching any
/// codegen workers for `batch`.
pub fn analyzeBatchForSingleCallers(zcu: *Zcu, batch: []const DeferredCodegen) Allocator.Error!void {
    try zcu.zest_inline_cache.syncExportedNavs(zcu);
    if (zcu.comp.config.incremental or zcu.zest_inline_cache.saw_partial_flush.load(.acquire)) return;
    if (zcu.zest_inline_cache.single_caller_analyzed) return;

    const gpa = zcu.gpa;
    const io = zcu.comp.io;
    const ip = &zcu.intern_pool;

    // Count direct call sites across ALL functions in the batch (including non-inlineable
    // callers like `export fn` and `noinline fn`). Counts saturate at 2 because only `== 1`
    // qualifies for single-caller promotion.
    var call_counts: std.AutoHashMapUnmanaged(InternPool.Index, u8) = .empty;
    defer call_counts.deinit(gpa);

    for (batch) |entry| {
        if (entry.air.instructions.len == 0) continue;
        try countDirectCallsInBody(gpa, entry.func_index, &entry.air, entry.air.getMainBody(), &call_counts);
    }

    var new_single_callers: std.AutoHashMapUnmanaged(InternPool.Index, void) = .empty;
    errdefer new_single_callers.deinit(gpa);

    var it = call_counts.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != 1) continue;
        const callee_ip = kv.key_ptr.*;
        const key = ip.indexToKey(callee_ip);
        if (key != .func) continue;
        if (zcu.zest_inline_cache.isExportedNav(io, key.func.owner_nav)) continue;
        if (!isCandidateCalleeFunc(zcu, callee_ip)) continue;
        try new_single_callers.put(gpa, callee_ip, {});
    }

    var old: std.AutoHashMapUnmanaged(InternPool.Index, void) = undefined;
    {
        zcu.zest_inline_cache.mutex.lockUncancelable(io);
        defer zcu.zest_inline_cache.mutex.unlock(io);
        old = zcu.zest_inline_cache.single_callers;
        zcu.zest_inline_cache.single_callers = new_single_callers;
    }
    old.deinit(gpa);
    zcu.zest_inline_cache.single_caller_analyzed = true;
}

/// Zero-allocation recursive walk over live AIR instructions counting direct calls.
/// Mirrors `collectDirectCallTargets` so dead/abandoned Sema slots are never inspected.
fn countDirectCallsInBody(
    gpa: Allocator,
    caller_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    call_counts: *std.AutoHashMapUnmanaged(InternPool.Index, u8),
) Allocator.Error!void {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .call, .call_never_tail, .call_never_inline, .call_always_tail => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |callee_ip| {
                    if (callee_ip == caller_func) {
                        // Direct self-recursion is never single-caller.
                        try call_counts.put(gpa, callee_ip, 2);
                    } else {
                        const gop = try call_counts.getOrPut(gpa, callee_ip);
                        gop.value_ptr.* = if (gop.found_existing) 2 else 1;
                    }
                }
            },
            .block, .loop => try countDirectCallsInBody(gpa, caller_func, air, air.unwrapBlock(inst).body, call_counts),
            .dbg_inline_block => try countDirectCallsInBody(gpa, caller_func, air, air.unwrapDbgBlock(inst).body, call_counts),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try countDirectCallsInBody(gpa, caller_func, air, cb.then_body, call_counts);
                try countDirectCallsInBody(gpa, caller_func, air, cb.else_body, call_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try countDirectCallsInBody(gpa, caller_func, air, case.body, call_counts);
                const eb = it.elseBody();
                if (eb.len > 0) try countDirectCallsInBody(gpa, caller_func, air, eb, call_counts);
            },
            .@"try", .try_cold => try countDirectCallsInBody(gpa, caller_func, air, air.unwrapTry(inst).else_body, call_counts),
            .try_ptr, .try_ptr_cold => try countDirectCallsInBody(gpa, caller_func, air, air.unwrapTryPtr(inst).else_body, call_counts),
            else => {},
        }
    }
}

/// Called on the Sema thread in `Zcu.PerThread.analyzeFuncBody` (or `flushDeferredZestCodegen`)
/// before dispatching codegen.
/// 1. Refreshes the exported `Nav` snapshot for C-ABI interposition safety.
/// 2. Caches `func_index`'s AIR if it is a small inlineable candidate.
/// 3. Eagerly ensures direct small candidate callees are analyzed so their AIR is in the cache
///    before this caller's codegen worker runs.
pub fn prepareInlineCache(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    // Refresh exports before caching/dispatching so codegen workers see newly added exports.
    try zcu.zest_inline_cache.syncExportedNavs(zcu);

    // Step 1: Cache `func_index` itself if eligible (or record `null` sentinel so we don't re-check).
    try cacheFuncAir(pt, func_index, air);

    // Step 2: Eagerly analyze direct callees if we are not nested inside an in-progress Sema
    // dependency chain and within the recursion cap.
    if (zcu.analysis_in_progress.count() == 0 and prepare_depth < MAX_PREPARE_DEPTH) {
        prepare_depth += 1;
        defer prepare_depth -= 1;

        var callees: std.ArrayListUnmanaged(InternPool.Index) = .empty;
        defer callees.deinit(gpa);
        try collectDirectCallTargets(zcu, func_index, air, air.getMainBody(), &callees);

        for (callees.items) |callee_func_index| {
            if (zcu.zest_inline_cache.contains(io, callee_func_index)) continue;
            if (zcu.analysis_in_progress.contains(.wrap(.{ .func = callee_func_index }))) continue;

            pt.ensureFuncBodyUpToDate(callee_func_index, null) catch |err| switch (err) {
                error.AnalysisFail => continue,
                error.OutOfMemory => return error.OutOfMemory,
                error.Canceled => return error.Canceled,
            };
        }
    }

    // Step 3: Always recompute and update conservative bottom-up `nocapture` param mask
    // so incremental re-analysis never leaves a stale non-zero mask behind.
    const nc_mask = try computeParamNoCapture(zcu, air);
    try zcu.zest_inline_cache.putParamNoCapture(io, gpa, func.owner_nav, nc_mask);
}

/// Returns true for calling conventions whose argument/return semantics match
/// direct AIR block splicing (no special prologue, stack, or varargs machinery).
fn isInlineableCallingConvention(cc: std.lang.CallingConvention) bool {
    return switch (cc) {
        .auto,
        .x86_64_sysv,
        .x86_64_win,
        .aarch64_aapcs,
        .aarch64_aapcs_darwin,
        => true,
        else => false,
    };
}

fn isCandidateCalleeFunc(zcu: *Zcu, callee_func_index: InternPool.Index) bool {
    const ip = &zcu.intern_pool;
    const key = ip.indexToKey(callee_func_index);
    if (key != .func) return false;
    const f = key.func;
    if (f.ty != f.uncoerced_ty) return false;
    const ty_key = ip.indexToKey(f.ty);
    if (ty_key != .func_type) return false;
    const fn_info = ty_key.func_type;
    if (!isInlineableCallingConvention(fn_info.cc)) return false;
    if (fn_info.is_var_args) return false;
    if (fn_info.is_noinline) return false;
    if (fn_info.return_type == .noreturn_type) return false;
    const callee_mod = zcu.fileByIndex(zcu.navFileScopeIndex(f.owner_nav)).mod orelse return false;
    if (callee_mod.optimize_mode == .debug) return false;
    return true;
}

fn collectDirectCallTargets(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(InternPool.Index),
) Allocator.Error!void {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .call => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx != self_func and isCandidateCalleeFunc(zcu, ip_idx)) {
                        var dup = false;
                        for (out.items) |existing| {
                            if (existing == ip_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try out.append(zcu.gpa, ip_idx);
                    }
                }
            },
            .block, .loop => try collectDirectCallTargets(zcu, self_func, air, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectDirectCallTargets(zcu, self_func, air, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectDirectCallTargets(zcu, self_func, air, cb.then_body, out);
                try collectDirectCallTargets(zcu, self_func, air, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectDirectCallTargets(zcu, self_func, air, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectDirectCallTargets(zcu, self_func, air, eb, out);
            },
            .@"try", .try_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
    _ = ip;
}

pub fn isTagCloneableForInline(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        // Forbidden / frame-dependent / exotic payloads we skip inlining:
        .err_return_trace,
        .save_err_return_trace_index,
        .set_err_return_trace,
        .ret_addr,
        .frame_addr,
        .c_va_start,
        .c_va_arg,
        .c_va_copy,
        .c_va_end,
        .call_always_tail,
        .assembly,
        .shuffle_one,
        .shuffle_two,
        .cmp_vector,
        .cmp_vector_optimized,
        .reduce,
        .reduce_optimized,
        .array_to_vector,
        .legalize_compiler_rt_call,
        .inferred_alloc,
        .inferred_alloc_comptime,
        => false,
        else => true,
    };
}

/// Returns true if any `.br` reachable within `body` may target `target_blk`.
/// Fails closed (returns `true`) if `depth == 0` encounters nested control flow so
/// `bodyEndsInCold` never misclassifies a deeply nested hot `.block` as cold/diverging.
fn bodyHasBrTo(air: *const Air, body: []const Air.Inst.Index, target_blk: Air.Inst.Index, depth: u8) bool {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        switch (tags[bi]) {
            .br => {
                if (datas[bi].br.block_inst == target_blk) return true;
            },
            .block, .loop => {
                if (depth == 0) return true;
                if (bodyHasBrTo(air, air.unwrapBlock(inst).body, target_blk, depth - 1)) return true;
            },
            .dbg_inline_block => {
                if (depth == 0) return true;
                if (bodyHasBrTo(air, air.unwrapDbgBlock(inst).body, target_blk, depth - 1)) return true;
            },
            .cond_br => {
                if (depth == 0) return true;
                const cb = air.unwrapCondBr(inst);
                if (bodyHasBrTo(air, cb.then_body, target_blk, depth - 1)) return true;
                if (bodyHasBrTo(air, cb.else_body, target_blk, depth - 1)) return true;
            },
            .switch_br, .loop_switch_br => {
                if (depth == 0) return true;
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (bodyHasBrTo(air, case.body, target_blk, depth - 1)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and bodyHasBrTo(air, eb, target_blk, depth - 1)) return true;
            },
            .@"try", .try_cold => {
                if (depth == 0) return true;
                if (bodyHasBrTo(air, air.unwrapTry(inst).else_body, target_blk, depth - 1)) return true;
            },
            .try_ptr, .try_ptr_cold => {
                if (depth == 0) return true;
                if (bodyHasBrTo(air, air.unwrapTryPtr(inst).else_body, target_blk, depth - 1)) return true;
            },
            else => {},
        }
    }
    return false;
}

/// Returns true if every control-flow path through `body` ends in a diverging/cold sink
/// (`.unreach`, `.trap`, or a `.call*` returning `noreturn`).
/// Used on `cond_br` and `switch_br` arms so non-tiny helpers inside panic/abort/error
/// paths stay out-of-line instead of bloating hot callers.
fn bodyEndsInCold(zcu: *const Zcu, air: *const Air, body: []const Air.Inst.Index, depth: u8) bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    var i: usize = body.len;
    while (i > 0) {
        i -= 1;
        const inst = body[i];
        switch (tags[@backingInt(inst)]) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
            .unreach, .trap => return true,
            .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                return air.typeOfIndex(inst, ip).toIntern() == .noreturn_type;
            },
            .block, .dbg_inline_block => {
                if (depth == 0) return false;
                const inner = if (tags[@backingInt(inst)] == .block)
                    air.unwrapBlock(inst).body
                else
                    air.unwrapDbgBlock(inst).body;
                // A block diverges only if its body ends in cold AND no inner `.br` escapes it.
                return bodyEndsInCold(zcu, air, inner, depth - 1) and
                    !bodyHasBrTo(air, inner, inst, depth - 1);
            },
            .cond_br => {
                if (depth == 0) return false;
                const cb = air.unwrapCondBr(inst);
                return bodyEndsInCold(zcu, air, cb.then_body, depth - 1) and
                    bodyEndsInCold(zcu, air, cb.else_body, depth - 1);
            },
            else => return false,
        }
    }
    return false;
}

const CondBrCold = struct {
    then_cold: bool,
    else_cold: bool,
};

/// Computes coldness for both arms of a `.cond_br` instruction from enclosing `in_cold`,
/// explicit branch hints (`.unlikely`/`.cold` and opposite `.likely`), error-union checks
/// (`.is_err*`/`.is_non_err*`), and diverging arm sinks (`bodyEndsInCold`).
/// Shared across callee classification, caller fast-path analysis, and inlining so all
/// three passes agree on which paths are cold.
fn condBrArmCold(zcu: *const Zcu, air: *const Air, inst: Air.Inst.Index, in_cold: bool) CondBrCold {
    const bi = @backingInt(inst);
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    const header = air.extraData(Air.CondBr, datas[bi].pl_op.payload).data;
    const cb = air.unwrapCondBr(inst);
    var then_cold = in_cold or header.branch_hints.true == .unlikely or header.branch_hints.true == .cold or
        header.branch_hints.false == .likely or bodyEndsInCold(zcu, air, cb.then_body, 4);
    var else_cold = in_cold or header.branch_hints.false == .unlikely or header.branch_hints.false == .cold or
        header.branch_hints.true == .likely or bodyEndsInCold(zcu, air, cb.else_body, 4);
    if (cb.condition.toIndexAllowNone()) |cond_idx| {
        switch (tags[@backingInt(cond_idx)]) {
            .is_err, .is_err_ptr => then_cold = true,
            .is_non_err, .is_non_err_ptr => else_cold = true,
            else => {},
        }
    }
    return .{ .then_cold = then_cold, .else_cold = else_cold };
}

/// Computes coldness for a single `.switch_br`/`.loop_switch_br` arm from enclosing `in_cold`,
/// its branch hint, and whether the arm diverges (`bodyEndsInCold`).
fn switchArmCold(zcu: *const Zcu, air: *const Air, hint: std.lang.BranchHint, body: []const Air.Inst.Index, in_cold: bool) bool {
    return in_cold or hint == .unlikely or hint == .cold or bodyEndsInCold(zcu, air, body, 4);
}

/// Returns true if an interned constant is `undefined` or contains an `undefined`
/// active payload/field. Inactive optional `null` and error-union error payloads are
/// excluded so normal error/null-returning helpers stay inlineable.
fn internedContainsUndefValue(ip: *const InternPool, idx: InternPool.Index, depth: u8) bool {
    if (ip.isUndef(idx)) return true;
    if (depth == 0) return true;
    return switch (ip.indexToKey(idx)) {
        .undef => true,
        .bitpack => |bp| internedContainsUndefValue(ip, bp.backing_int_val, depth - 1),
        .opt => |o| if (o.val == .none) false else internedContainsUndefValue(ip, o.val, depth - 1),
        .error_union => |eu| switch (eu.val) {
            .err_name => false,
            .payload => |p| internedContainsUndefValue(ip, p, depth - 1),
        },
        .slice => |s| ip.isUndef(s.ptr) or ip.isUndef(s.len),
        .un => |u| (u.tag != .none and ip.isUndef(u.tag)) or internedContainsUndefValue(ip, u.val, depth - 1),
        .aggregate => |agg| switch (agg.storage) {
            .bytes => false,
            .elems => |elems| blk: {
                for (elems) |e| {
                    if (internedContainsUndefValue(ip, e, depth - 1)) break :blk true;
                }
                break :blk false;
            },
            .repeated_elem => |e| internedContainsUndefValue(ip, e, depth - 1),
        },
        else => false,
    };
}

/// Returns true if any `.br` in `body` targeting `target_blk` yields an operand that
/// may contain `undefined`.
fn bodyHasUndefBrTo(
    zcu: *const Zcu,
    air: *const Air,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
    depth: u8,
) bool {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        switch (tags[bi]) {
            .br => {
                const br = datas[bi].br;
                if (br.block_inst == target_blk and retSafeOperandMayContainUndef(zcu, air, br.operand, depth)) {
                    return true;
                }
            },
            .block, .loop => if (bodyHasUndefBrTo(zcu, air, air.unwrapBlock(inst).body, target_blk, depth)) return true,
            .dbg_inline_block => if (bodyHasUndefBrTo(zcu, air, air.unwrapDbgBlock(inst).body, target_blk, depth)) return true,
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (bodyHasUndefBrTo(zcu, air, cb.then_body, target_blk, depth)) return true;
                if (bodyHasUndefBrTo(zcu, air, cb.else_body, target_blk, depth)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (bodyHasUndefBrTo(zcu, air, case.body, target_blk, depth)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and bodyHasUndefBrTo(zcu, air, eb, target_blk, depth)) return true;
            },
            .@"try", .try_cold => if (bodyHasUndefBrTo(zcu, air, air.unwrapTry(inst).else_body, target_blk, depth)) return true,
            .try_ptr, .try_ptr_cold => if (bodyHasUndefBrTo(zcu, air, air.unwrapTryPtr(inst).else_body, target_blk, depth)) return true,
            else => {},
        }
    }
    return false;
}

/// Returns true if `ref` (the operand of a callee `.ret_safe`) is or may directly produce
/// an `undefined` value. Because inlining lowers `.ret_safe` to `.br` (which has no `0xaa`
/// safety-poisoning semantics), such callees must not be inlined so their `ret_safe`
/// materializes `0xaa` bytes even when the caller has runtime safety disabled.
fn retSafeOperandMayContainUndef(zcu: *const Zcu, air: *const Air, ref: Air.Inst.Ref, depth: u8) bool {
    const ip = &zcu.intern_pool;
    if (ref.toInterned()) |rip| return internedContainsUndefValue(ip, rip, 4);
    if (depth == 0) return true;
    const idx = ref.toIndexAllowNone() orelse return false;
    const bi = @backingInt(idx);
    const tag = air.instructions.items(.tag)[bi];
    const data = air.instructions.items(.data)[bi];
    return switch (tag) {
        .aggregate_init => blk: {
            const ty_pl = data.ty_pl;
            const elem_count: usize = switch (ty_pl.ty.zigTypeTag(zcu)) {
                .@"struct" => ty_pl.ty.structFieldCount(zcu),
                .array => @intCast(ty_pl.ty.arrayLen(zcu)),
                .vector => @intCast(ty_pl.ty.vectorLen(zcu)),
                else => break :blk true,
            };
            const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[ty_pl.payload..][0..elem_count]);
            for (elems) |e| {
                if (retSafeOperandMayContainUndef(zcu, air, e, depth - 1)) break :blk true;
            }
            break :blk false;
        },
        .slice => blk: {
            const extra = air.extraData(Air.Bin, data.ty_pl.payload).data;
            break :blk retSafeOperandMayContainUndef(zcu, air, extra.lhs, depth - 1) or
                retSafeOperandMayContainUndef(zcu, air, extra.rhs, depth - 1);
        },
        .union_init => retSafeOperandMayContainUndef(zcu, air, air.extraData(Air.UnionInit, data.ty_pl.payload).data.init, depth - 1),
        .splat, .wrap_optional, .wrap_errunion_payload, .bit_cast, .bit_cast_safe => retSafeOperandMayContainUndef(zcu, air, data.ty_op.operand, depth - 1),
        .block => bodyHasUndefBrTo(zcu, air, air.unwrapBlock(idx).body, idx, depth - 1),
        .dbg_inline_block => bodyHasUndefBrTo(zcu, air, air.unwrapDbgBlock(idx).body, idx, depth - 1),
        else => false,
    };
}

/// Matches libc `returns_twice` functions (`setjmp`/`sigsetjmp`/`vfork`/`getcontext`
/// variants) whose callers and callees cannot safely participate in inlining because
/// moving the save frame or promoting stack locals across `longjmp` breaks returning twice.
fn isReturnsTwiceName(s: []const u8) bool {
    const names = [_][]const u8{
        "setjmp",
        "_setjmp",
        "_setjmp3",
        "_setjmpex",
        "qsetjmp",
        "sigsetjmp",
        "__sigsetjmp",
        "vfork",
        "__vfork",
        "getcontext",
        "swapcontext",
        "savectx",
    };
    for (names) |name| {
        if (std.mem.eql(u8, s, name)) return true;
        if (s.len > name.len and s[s.len - name.len - 1] == '.' and std.mem.endsWith(u8, s, name)) {
            return true;
        }
    }
    return false;
}

/// Returns true if a direct callee refers to a `returns_twice` function.
fn isReturnsTwiceCallee(ip: *const InternPool, callee_ip: InternPool.Index) bool {
    const owner_nav: InternPool.Nav.Index = switch (ip.indexToKey(callee_ip)) {
        .func => |f| f.owner_nav,
        .@"extern" => |e| blk: {
            if (isReturnsTwiceName(e.name.toSlice(ip))) return true;
            break :blk e.owner_nav;
        },
        .ptr => |p| if (p.byte_offset == 0 and p.base_addr == .nav) p.base_addr.nav else return false,
        else => return false,
    };
    const nav_obj = ip.getNav(owner_nav);
    if (isReturnsTwiceName(nav_obj.name.toSlice(ip))) return true;
    if (isReturnsTwiceName(nav_obj.fqn.toSlice(ip))) return true;
    if (nav_obj.resolved != null) {
        if (nav_obj.getExtern(ip)) |ext| {
            if (isReturnsTwiceName(ext.name.toSlice(ip))) return true;
        }
    }
    return false;
}

/// Zero-allocation recursive scan over live AIR instructions returning true if any
/// direct call targets a `returns_twice` function (`setjmp`/`sigsetjmp`/etc.).
/// Used at the start of `inlineSmallCalls` so helpers taking `&caller_local` are never
/// spliced into a `setjmp` caller (where `mem2reg` could promote the local into a register
/// clobbered across `longjmp`).
pub fn bodyCallsReturnsTwice(ip: *const InternPool, air: *const Air, body: []const Air.Inst.Index) bool {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .call, .call_never_tail, .call_never_inline, .call_always_tail => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |callee_ip| {
                    if (isReturnsTwiceCallee(ip, callee_ip)) return true;
                }
            },
            .block, .loop => if (bodyCallsReturnsTwice(ip, air, air.unwrapBlock(inst).body)) return true,
            .dbg_inline_block => if (bodyCallsReturnsTwice(ip, air, air.unwrapDbgBlock(inst).body)) return true,
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (bodyCallsReturnsTwice(ip, air, cb.then_body)) return true;
                if (bodyCallsReturnsTwice(ip, air, cb.else_body)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (bodyCallsReturnsTwice(ip, air, case.body)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and bodyCallsReturnsTwice(ip, air, eb)) return true;
            },
            .@"try", .try_cold => if (bodyCallsReturnsTwice(ip, air, air.unwrapTry(inst).else_body)) return true,
            .try_ptr, .try_ptr_cold => if (bodyCallsReturnsTwice(ip, air, air.unwrapTryPtr(inst).else_body)) return true,
            else => {},
        }
    }
    return false;
}

fn checkBodyInlineable(
    gpa: Allocator,
    zcu: *const Zcu,
    air: *const Air,
    body: []const Air.Inst.Index,
    self_func: InternPool.Index,
    in_cold: bool,
    hot_non_dbg_len: *usize,
    non_trivial_hot_len: *usize,
    arg_count: *usize,
    ret_count: *usize,
    has_indirect_call: *bool,
    has_any_call: *bool,
    has_hot_call: *bool,
    has_noninlineable_hot_call: *bool,
    inline_bulk_mem_count: *u16,
    has_large_switch: *bool,
    hot_call_count: *u16,
    stack_frame_bytes: *u32,
    has_loop: *bool,
    has_atomic: *bool,
    direct_callees: *std.ArrayListUnmanaged(InternPool.Index),
) Allocator.Error!bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        if (!isTagCloneableForInline(tag)) return false;
        if (!in_cold) {
            switch (tag) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
                .block, .br, .dbg_inline_block => hot_non_dbg_len.* += 1,
                else => {
                    hot_non_dbg_len.* += 1;
                    non_trivial_hot_len.* += 1;
                },
            }
        }
        switch (tag) {
            .arg => arg_count.* += 1,
            .alloc, .ret_ptr => {
                // Both `.alloc` and `.ret_ptr` become stack slots in the caller's prologue
                // (even when lexically inside a cold arm). Ignore small scalar/slice locals
                // (`<= STACK_ALLOC_MIN_COUNT_BYTES`) that `mem2reg` promotes to registers so
                // leaf arithmetic helpers (e.g. `Wyhash.hash` with inlined `var a, b: u64`)
                // are not penalized for promotable locals, while real buffers/structs are capped.
                const ptr_ty = datas[bi].ty;
                if (ptr_ty.zigTypeTag(zcu) == .pointer) {
                    const elem_ty = ptr_ty.childType(zcu);
                    if (elem_ty.hasRuntimeBits(zcu)) {
                        const sz = elem_ty.abiSize(zcu);
                        if (sz > STACK_ALLOC_MIN_COUNT_BYTES) {
                            stack_frame_bytes.* +|= @intCast(@min(sz, std.math.maxInt(u32)));
                        }
                    }
                }
            },
            .ret, .ret_load => ret_count.* += 1,
            .ret_safe => {
                if (retSafeOperandMayContainUndef(zcu, air, datas[bi].un_op, 4)) return false;
                ret_count.* += 1;
            },
            .cmpxchg_strong, .cmpxchg_weak, .atomic_rmw => {
                has_atomic.* = true;
            },
            .memcpy, .memset, .memset_safe => {
                has_any_call.* = true;
                if (!in_cold) {
                    has_hot_call.* = true;
                    inline_bulk_mem_count.* +|= 1;
                    hot_call_count.* +|= 1;
                }
            },
            .memmove => {
                has_any_call.* = true;
                if (!in_cold) {
                    has_hot_call.* = true;
                    has_noninlineable_hot_call.* = true;
                    hot_call_count.* +|= 1;
                }
            },
            .call, .call_never_tail, .call_never_inline => {
                has_any_call.* = true;
                const call = air.unwrapCall(inst);
                const is_noreturn = air.typeOfIndex(inst, ip).toIntern() == .noreturn_type;
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx == self_func) return false; // direct recursion
                    if (isReturnsTwiceCallee(ip, ip_idx)) return false; // setjmp/sigsetjmp frame hazard
                    if (!in_cold) {
                        if (!is_noreturn) {
                            has_hot_call.* = true;
                            hot_call_count.* +|= 1;
                            if (tag != .call or ip.indexToKey(ip_idx) != .func) {
                                has_noninlineable_hot_call.* = true;
                            }
                        }
                        var dup = false;
                        for (direct_callees.items) |existing| {
                            if (existing == ip_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try direct_callees.append(gpa, ip_idx);
                    }
                } else {
                    has_indirect_call.* = true;
                    if (!in_cold and !is_noreturn) {
                        has_hot_call.* = true;
                        has_noninlineable_hot_call.* = true;
                        hot_call_count.* +|= 1;
                    }
                }
            },
            .block => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapBlock(inst).body, self_func, in_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
            },
            .loop => {
                has_loop.* = true;
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapBlock(inst).body, self_func, in_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
            },
            .dbg_inline_block => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapDbgBlock(inst).body, self_func, in_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
            },
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                const cold = condBrArmCold(zcu, air, inst, in_cold);
                if (!try checkBodyInlineable(gpa, zcu, air, cb.then_body, self_func, cold.then_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
                if (!try checkBodyInlineable(gpa, zcu, air, cb.else_body, self_func, cold.else_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
            },
            .switch_br, .loop_switch_br => {
                if (tag == .loop_switch_br) has_loop.* = true;
                const sw = air.unwrapSwitch(inst);
                if (sw.cases_len >= LARGE_SWITCH_CASES_THRESHOLD) has_large_switch.* = true;
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    const case_cold = switchArmCold(zcu, air, sw.getHint(case.idx), case.body, in_cold);
                    if (!try checkBodyInlineable(gpa, zcu, air, case.body, self_func, case_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    const else_cold = switchArmCold(zcu, air, sw.getElseHint(), eb, in_cold);
                    if (!try checkBodyInlineable(gpa, zcu, air, eb, self_func, else_cold, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
                }
            },
            .@"try", .try_cold => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapTry(inst).else_body, self_func, true, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
            },
            .try_ptr, .try_ptr_cold => {
                if (!try checkBodyInlineable(gpa, zcu, air, air.unwrapTryPtr(inst).else_body, self_func, true, hot_non_dbg_len, non_trivial_hot_len, arg_count, ret_count, has_indirect_call, has_any_call, has_hot_call, has_noninlineable_hot_call, inline_bulk_mem_count, has_large_switch, hot_call_count, stack_frame_bytes, has_loop, has_atomic, direct_callees)) return false;
            },
            else => {},
        }
    }
    return true;
}

fn classifyAndCloneCalleeAir(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!CacheEntry {
    const zcu = pt.zcu;
    if (air.instructions.len == 0) return .not_inlineable;

    var non_dbg_len: usize = 0;
    var has_alloc_marker = false;
    const scan_tags = air.instructions.items(.tag);
    for (scan_tags, 0..) |t, idx| {
        switch (t) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {},
            .ret_addr => {
                non_dbg_len += 1;
                has_alloc_marker = true;
            },
            .call, .call_never_tail, .call_never_inline => {
                non_dbg_len += 1;
                const call = air.unwrapCall(@fromBackingInt(@as(u32, @intCast(idx))));
                if (call.callee.toInterned() == null) has_alloc_marker = true;
            },
            else => non_dbg_len += 1,
        }
    }
    const reject_entry: CacheEntry = if (has_alloc_marker) .opaque_alloc else .not_inlineable;

    if (!isCandidateCalleeFunc(zcu, func_index)) return reject_entry;
    if (non_dbg_len == 0 or non_dbg_len > MAX_RAW_CONST_ARG_INSTS) return reject_entry;

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    var hot_non_dbg_len: usize = 0;
    var non_trivial_hot_len: usize = 0;
    var arg_count: usize = 0;
    var ret_count: usize = 0;
    var has_indirect_call = false;
    var has_any_call = false;
    var has_hot_call = false;
    var has_noninlineable_hot_call = false;
    var inline_bulk_mem_count: u16 = 0;
    var has_large_switch = false;
    var hot_call_count: u16 = 0;
    var stack_frame_bytes: u32 = 0;
    var has_loop = false;
    var has_atomic = false;
    var direct_callees_list: std.ArrayListUnmanaged(InternPool.Index) = .empty;
    defer direct_callees_list.deinit(gpa);
    if (!try checkBodyInlineable(gpa, zcu, air, air.getMainBody(), func_index, false, &hot_non_dbg_len, &non_trivial_hot_len, &arg_count, &ret_count, &has_indirect_call, &has_any_call, &has_hot_call, &has_noninlineable_hot_call, &inline_bulk_mem_count, &has_large_switch, &hot_call_count, &stack_frame_bytes, &has_loop, &has_atomic, &direct_callees_list)) return reject_entry;
    // Tiny straight-line `.memcpy`/`.memset`/`.memset_safe` wrappers (0 loops, 0 indirect calls,
    // 0 real direct calls, <= 64B stack, <= 32 non-block/br live AIR insts, <= 96 total insts)
    // lower directly to inline GP-only `rep_movsq_fast`/`rep_stosq_*` with zero calls and zero
    // prologue pushes, so they qualify as effectively-leaf instead of being blocked by
    // `caller_has_leaf_fast_path`.
    const is_tiny_mem_helper = inline_bulk_mem_count > 0 and
        !has_noninlineable_hot_call and
        !has_indirect_call and
        !has_loop and
        !has_large_switch and
        direct_callees_list.items.len == 0 and
        stack_frame_bytes <= 64 and
        hot_call_count <= 2 and
        non_trivial_hot_len <= 32 and
        non_dbg_len <= 96;
    if (inline_bulk_mem_count > 0 and !is_tiny_mem_helper) {
        has_noninlineable_hot_call = true;
    }
    comptime {
        std.debug.assert(MAX_SINGLE_CALLER_INSTS <= MAX_CONST_ARG_INLINE_INSTS);
    }
    if (non_dbg_len > MAX_CONST_ARG_INLINE_INSTS and hot_non_dbg_len > MAX_SAFE_CONST_ARG_HOT_INSTS) return reject_entry;
    // A non-noreturn `.block` MUST be targeted by at least one `.br` (from a callee `.ret`/`.ret_safe`/`.ret_load`),
    // otherwise `Air.Liveness` rejects it as an unterminated block. Skip callees whose body never returns
    // (e.g. `std.process.cleanExit` in Release mode, which has return type `void` but ends in `exit(0)`).
    if (ret_count == 0) return reject_entry;

    const func_key = ip.indexToKey(func_index).func;
    const callee_mod = zcu.fileByIndex(zcu.navFileScopeIndex(func_key.owner_nav)).mod orelse return reject_entry;
    const fn_info = ip.indexToKey(func_key.ty).func_type;
    const param_types = fn_info.param_types.get(ip);

    // Count non-OPV (non-one-possible-value) parameters. `PerThread.analyzeFuncBody` emits `.arg`
    // instructions only for non-OPV params, whereas `.call` sites pass all `param_types.len` args.
    var non_opv_count: usize = 0;
    for (param_types) |pt_ip| {
        const pty: Type = .fromInterned(pt_ip);
        if (pty.isGenericPoison()) return reject_entry;
        if (pty.classify(zcu) != .one_possible_value) {
            non_opv_count += 1;
        }
    }
    if (arg_count != non_opv_count) return reject_entry;

    const ret_type: Type = .fromInterned(fn_info.return_type);
    if (ret_type.isGenericPoison()) return reject_entry;
    const ret_opv: ?InternPool.Index = if (ret_type.classify(zcu) == .one_possible_value)
        (if (try ret_type.onePossibleValue(pt)) |v| v.toIntern() else return reject_entry)
    else
        null;

    const arg_param_indices = try gpa.alloc(u32, arg_count);
    errdefer gpa.free(arg_param_indices);
    const arg_types = try gpa.alloc(InternPool.Index, arg_count);
    errdefer gpa.free(arg_types);

    var mapped_k: usize = 0;
    for (param_types, 0..) |pt_ip, param_i| {
        const pty: Type = .fromInterned(pt_ip);
        if (pty.classify(zcu) != .one_possible_value) {
            arg_param_indices[mapped_k] = @intCast(param_i);
            arg_types[mapped_k] = pt_ip;
            mapped_k += 1;
        }
    }

    // Verify `.arg` instructions in main body match the expected non-OPV parameter types in order.
    var next_arg: usize = 0;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (air.getMainBody()) |inst| {
        if (tags[@backingInt(inst)] == .arg) {
            if (next_arg >= arg_count or datas[@backingInt(inst)].arg.ty.toIntern() != arg_types[next_arg]) {
                gpa.free(arg_param_indices);
                gpa.free(arg_types);
                return reject_entry;
            }
            next_arg += 1;
        }
    }
    if (next_arg != arg_count) {
        gpa.free(arg_param_indices);
        gpa.free(arg_types);
        return reject_entry;
    }

    const direct_callees = try direct_callees_list.toOwnedSlice(gpa);
    errdefer gpa.free(direct_callees);

    // Clone `air.instructions` and `air.extra`.
    var cloned_insts: std.MultiArrayList(Air.Inst) = .empty;
    errdefer cloned_insts.deinit(gpa);
    try cloned_insts.ensureTotalCapacity(gpa, air.instructions.len);
    for (0..air.instructions.len) |i| {
        cloned_insts.appendAssumeCapacity(.{
            .tag = tags[i],
            .data = datas[i],
        });
    }

    var cloned_extra: std.ArrayList(u32) = .empty;
    errdefer cloned_extra.deinit(gpa);
    try cloned_extra.appendSlice(gpa, air.extra.items);

    const entry = try gpa.create(CachedAir);
    entry.* = .{
        .air = .{
            .instructions = cloned_insts.slice(),
            .extra = cloned_extra,
        },
        .non_dbg_len = @intCast(non_dbg_len),
        .hot_non_dbg_len = @intCast(hot_non_dbg_len),
        .call_arg_count = @intCast(param_types.len),
        .arg_param_indices = arg_param_indices,
        .arg_types = arg_types,
        .ret_ty = fn_info.return_type,
        .ret_opv = ret_opv,
        .has_indirect_call = has_indirect_call,
        .has_any_call = has_any_call,
        .has_hot_call = has_hot_call,
        .has_noninlineable_hot_call = has_noninlineable_hot_call,
        .has_large_switch = has_large_switch,
        .hot_call_count = hot_call_count,
        .stack_frame_bytes = stack_frame_bytes,
        .has_loop = has_loop,
        .is_error_union_ret = ret_type.zigTypeTag(zcu) == .error_union,
        .owner_nav = func_key.owner_nav,
        .is_c_cc = fn_info.cc != .auto,
        .is_pic_or_dyn = isInterposableBuild(zcu, callee_mod.pic),
        .has_atomic = has_atomic,
        .direct_callees = direct_callees,
    };
    return .{ .inlineable = entry };
}

/// Runs on the codegen thread before `air.legalize` and `ZestOpt.optimize`.
/// Replaces direct `.call`s to small cached callees with inlined `.block`s.
/// Uses 2-phase hot-before-cold inlining:
/// - Phase 1: in-loop calls (non-cold) + tiny callees (`<= MAX_TINY_INLINE_INSTS`) anywhere.
/// - Phase 2: remaining non-loop calls with whatever budget remains.
pub fn inlineSmallCalls(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    // Callers invoking `setjmp`/`sigsetjmp`/etc. cannot safely inline helpers that take
    // `&caller_local` (since `mem2reg` could promote that local into a register clobbered
    // across `longjmp`). Only zero-argument trivial pure-leaf helpers (e.g. constant
    // zero-initializers `xor eax, eax; ret`) are permitted inside such callers.
    const caller_calls_returns_twice = air.instructions.len > 0 and bodyCallsReturnsTwice(&zcu.intern_pool, air, air.getMainBody());
    const log_stats = zcu.comp.environ_map.get("ZEST_INLINE_STATS") != null;
    const caller_nav = zcu.funcInfo(func_index).owner_nav;
    const caller_mod = zcu.fileByIndex(zcu.navFileScopeIndex(caller_nav)).mod;
    const caller_is_pic_or_dyn = if (caller_mod) |m|
        isInterposableBuild(zcu, m.pic)
    else
        isInterposableBuild(zcu, false);
    // On incremental or partial-flush builds, late `comptime { @export(...); }` statements
    // may not yet be visible in `exported_navs`, so C-ABI inlining is disabled for soundness.
    const allow_c_cc_inline = !zcu.comp.config.incremental and
        !zcu.zest_inline_cache.saw_partial_flush.load(.acquire);
    const c_abi_policy = CAbiPolicy.init(allow_c_cc_inline, caller_is_pic_or_dyn);
    const caller_has_leaf_fast_path = air.instructions.len > 0 and
        callerHasLeafFastPath(zcu, func_index, air, c_abi_policy);

    var ctx: InlineCtx = .{
        .zcu = zcu,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .remaining_budget = MAX_INLINE_GROWTH,
        .remaining_tiny_budget = MAX_TINY_GROWTH,
        .remaining_trivial_inlines = MAX_TRIVIAL_LEAF_INLINES,
        .remaining_stack_bytes = if (caller_has_leaf_fast_path) MAX_INLINE_STACK_FRAME_BYTES else MAX_CUMULATIVE_INLINE_STACK_BYTES,
        .const_arg_loop_inlines = 0,
        .c_abi_policy = c_abi_policy,
        .caller_has_leaf_fast_path = caller_has_leaf_fast_path,
        .caller_calls_returns_twice = caller_calls_returns_twice,
        .log_stats = log_stats,
        .stats_total = 0,
        .stats_c_cc = 0,
        .stats_single_caller = 0,
        .stats_indirect = 0,
        .stats_atomic = 0,
        .stack = undefined,
    };
    ctx.stack[0] = func_index;
    defer {
        air.instructions = ctx.air_instructions.slice();
    }

    // Phase 1: Hot loops + tiny callees (e.g. `debug.assert`, `capacity`, `header`, `keys`, `isFree`, `isUsed`).
    try ctx.inlineBody(ctx.air.getMainBody(), 0, 0, .none, .straight_line, .hot_first);

    // Phase 2: Remaining non-loop calls with whatever budget remains.
    ctx.air.instructions = ctx.air_instructions.slice();
    try ctx.inlineBody(ctx.air.getMainBody(), 0, 0, .none, .straight_line, .remaining);

    if (ctx.log_stats and ctx.stats_total > 0) {
        const io = zcu.comp.io;
        const ip = &zcu.intern_pool;
        const fqn = ip.getNav(zcu.funcInfo(func_index).owner_nav).fqn.toSlice(ip);
        if (io.lockStderr(&.{}, null)) |stderr| {
            defer io.unlockStderr();
            const w = &stderr.file_writer.interface;
            w.print("ZEST_INLINE_STATS fn={s} total={d} c_cc={d} single_caller={d} indirect={d} atomic={d}\n", .{
                fqn,
                ctx.stats_total,
                ctx.stats_c_cc,
                ctx.stats_single_caller,
                ctx.stats_indirect,
                ctx.stats_atomic,
            }) catch {};
            w.flush() catch {};
        } else |_| {}
    }
}

/// Small stack-allocated per-caller memo table avoiding repeated `InlineCache.mutex`
/// acquisitions when `callerHasLeafFastPath` checks the same helper across multiple
/// branches or across both `countCallerNonLeafCalls` and `bodyHasZeroCallPathToRet`.
const LeafMemo = struct {
    keys: [32]InternPool.Index = undefined,
    vals: [32]bool = undefined,
    len: usize = 0,

    fn get(self: *const LeafMemo, key: InternPool.Index) ?bool {
        for (self.keys[0..self.len], self.vals[0..self.len]) |k, v| {
            if (k == key) return v;
        }
        return null;
    }

    fn put(self: *LeafMemo, key: InternPool.Index, val: bool) void {
        if (self.len < self.keys.len) {
            self.keys[self.len] = key;
            self.vals[self.len] = val;
            self.len += 1;
        }
    }
};

/// Returns true if `cached` (a cached inlineable callee) transitively resolves to pure-leaf
/// code with zero indirect, extern, bulk-memory, `never_inline`, or non-inlineable calls
/// within `hops` levels and `visit_budget` cache lookups (memoized via `memo`).
/// `max_first_hop_len` bounds direct sub-callees on the first hop (allowing e.g. `HashMap`
/// probing -> `Wyhash.hash` const-len specialization), while deeper hops are strictly
/// bounded by `160` insts so large non-pure-leaf DAGs cannot over-promote to the leaf tier.
fn cachedIsEffectivelyLeaf(
    zcu: *Zcu,
    cached: *const CachedAir,
    c_abi_policy: CAbiPolicy,
    max_first_hop_len: usize,
    hops: u8,
    visit_budget: *u8,
    memo: *LeafMemo,
) bool {
    if (cached.has_indirect_call or cached.has_noninlineable_hot_call) return false;
    if (!cached.has_hot_call) return true;
    if (hops == 0) return false;
    const io = zcu.comp.io;
    const ip = &zcu.intern_pool;
    for (cached.direct_callees) |sub_ip| {
        if (ip.indexToKey(sub_ip) == .func) {
            const fty = ip.indexToKey(ip.indexToKey(sub_ip).func.ty);
            if (fty == .func_type and fty.func_type.return_type == .noreturn_type) continue;
        }
        if (memo.get(sub_ip)) |known| {
            if (!known) return false;
            continue;
        }
        if (visit_budget.* == 0) return false;
        visit_budget.* -= 1;

        const sub_ok = blk: {
            const sub_lookup = zcu.zest_inline_cache.lookupForInline(io, sub_ip) orelse break :blk false;
            const sub = sub_lookup.cached;
            if (!c_abi_policy.allowsCallee(sub.is_c_cc, sub.is_pic_or_dyn, sub_lookup.export_linkage)) break :blk false;
            if (sub.non_dbg_len > max_first_hop_len) break :blk false;
            if (sub.stack_frame_bytes > MAX_INLINE_STACK_FRAME_BYTES) break :blk false;
            if (sub.is_error_union_ret and sub.has_loop) break :blk false;
            if (sub.is_error_union_ret and sub.has_hot_call and sub.non_dbg_len > MAX_INLINE_INSTS) break :blk false;
            const next_max_len: usize = if (sub.non_dbg_len <= 64) max_first_hop_len else 160;
            break :blk cachedIsEffectivelyLeaf(zcu, sub, c_abi_policy, next_max_len, hops - 1, visit_budget, memo);
        };
        memo.put(sub_ip, sub_ok);
        if (!sub_ok) return false;
    }
    return true;
}

/// Returns true if a direct `.call` to `callee_ip` is eligible to inline into zero-call
/// pure-leaf code under the normal (non-single-caller) leaf budget, respecting interposition,
/// stack-frame, and error-union caps. Matches `inlineBody`'s admission rules so
/// `callerHasLeafFastPath` never treats an un-inlined call as a zero-call fast path.
fn calleeWillInlineToLeaf(
    zcu: *Zcu,
    self_func: InternPool.Index,
    callee_ip: InternPool.Index,
    c_abi_policy: CAbiPolicy,
    memo: *LeafMemo,
) bool {
    if (callee_ip == self_func) return false;
    if (memo.get(callee_ip)) |cached_res| return cached_res;

    const io = zcu.comp.io;
    const result = blk: {
        const lookup = zcu.zest_inline_cache.lookupForInline(io, callee_ip) orelse break :blk false;
        const cached = lookup.cached;
        if (!c_abi_policy.allowsCallee(cached.is_c_cc, cached.is_pic_or_dyn, lookup.export_linkage)) break :blk false;
        if (cached.stack_frame_bytes > MAX_INLINE_STACK_FRAME_BYTES) break :blk false;
        if (cached.has_large_switch) break :blk false;
        if (cached.is_error_union_ret and cached.has_loop) break :blk false;
        if (cached.is_error_union_ret and cached.has_hot_call and cached.non_dbg_len > MAX_INLINE_INSTS) break :blk false;
        if (cached.non_dbg_len > 160) break :blk false;
        var visits: u8 = MAX_LEAF_CHECK_VISITS;
        var sub_memo: LeafMemo = .{};
        break :blk cachedIsEffectivelyLeaf(zcu, cached, c_abi_policy, 160, 2, &visits, &sub_memo);
    };
    memo.put(callee_ip, result);
    return result;
}

/// Tracks an enclosing lexical `.block`/`.dbg_inline_block` during `bodyHasZeroCallPathToRet`
/// so any `.br` exiting that block along a zero-call path marks `can_break_clean = true`,
/// allowing execution after the block (e.g. after a `while (cond)` loop) to continue cleanly.
const FastPathBlockState = struct {
    inst: Air.Inst.Index,
    can_break_clean: bool,
};

/// Zero-allocation structured-AIR reachability scan checking whether `body` has a non-cold
/// path to `.ret`/`.ret_safe`/`.ret_load` that executes zero non-inlined hot calls.
/// Cold/error arms (`try` else bodies, `.unlikely`/`.cold` hints, `is_err` arms, diverging
/// arms) are skipped so callers whose only zero-call return is an error guard do not get
/// misclassified as leaf fast-path wrappers.
fn bodyHasZeroCallPathToRet(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    c_abi_policy: CAbiPolicy,
    block_stack: *[32]FastPathBlockState,
    stack_len: *usize,
    memo: *LeafMemo,
) bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        switch (tags[bi]) {
            .ret, .ret_safe, .ret_load => return true,
            .unreach, .trap, .repeat => return false,
            .br => {
                const target = datas[bi].br.block_inst;
                var idx = stack_len.*;
                while (idx > 0) {
                    idx -= 1;
                    if (block_stack[idx].inst == target) {
                        block_stack[idx].can_break_clean = true;
                        break;
                    }
                }
                return false;
            },
            .memcpy, .memmove, .memset, .memset_safe => return false,
            .call, .call_never_tail, .call_never_inline, .call_always_tail => {
                if (air.typeOfIndex(inst, ip).toIntern() == .noreturn_type) return false;
                if (tags[bi] != .call) return false;
                const call = air.unwrapCall(inst);
                const callee_ip = call.callee.toInterned() orelse return false;
                if (!calleeWillInlineToLeaf(zcu, self_func, callee_ip, c_abi_policy, memo)) {
                    return false;
                }
            },
            .block, .dbg_inline_block => {
                if (stack_len.* >= block_stack.len) return false;
                const slot = stack_len.*;
                block_stack[slot] = .{ .inst = inst, .can_break_clean = false };
                stack_len.* = slot + 1;
                const inner = if (tags[bi] == .block) air.unwrapBlock(inst).body else air.unwrapDbgBlock(inst).body;
                const ret_found = bodyHasZeroCallPathToRet(zcu, self_func, air, inner, c_abi_policy, block_stack, stack_len, memo);
                const broke_clean = block_stack[slot].can_break_clean;
                stack_len.* = slot;
                if (ret_found) return true;
                if (!broke_clean) return false;
            },
            .loop => {
                if (bodyHasZeroCallPathToRet(zcu, self_func, air, air.unwrapBlock(inst).body, c_abi_policy, block_stack, stack_len, memo)) {
                    return true;
                }
                return false;
            },
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                const cold = condBrArmCold(zcu, air, inst, false);
                if (!cold.then_cold and bodyHasZeroCallPathToRet(zcu, self_func, air, cb.then_body, c_abi_policy, block_stack, stack_len, memo)) return true;
                if (!cold.else_cold and bodyHasZeroCallPathToRet(zcu, self_func, air, cb.else_body, c_abi_policy, block_stack, stack_len, memo)) return true;
                return false;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (!switchArmCold(zcu, air, sw.getHint(case.idx), case.body, false)) {
                        if (bodyHasZeroCallPathToRet(zcu, self_func, air, case.body, c_abi_policy, block_stack, stack_len, memo)) return true;
                    }
                }
                const eb = it.elseBody();
                if (eb.len > 0 and !switchArmCold(zcu, air, sw.getElseHint(), eb, false)) {
                    if (bodyHasZeroCallPathToRet(zcu, self_func, air, eb, c_abi_policy, block_stack, stack_len, memo)) return true;
                }
                return false;
            },
            // `try` / `try_ptr` else bodies are cold error-return paths; only the non-error
            // fallthrough continues to the next instruction cleanly.
            .@"try", .try_cold, .try_ptr, .try_ptr_cold => {},
            else => {},
        }
    }
    return false;
}

/// Counts non-inlined hot calls and indirect calls in non-cold paths of a caller body.
/// Stops early once the caller already exceeds `MAX_LEAF_FAST_PATH_NONLEAF_CALLS` or has
/// an indirect call, distinguishing compact leaf fast-path wrappers (1–3 slow-path calls)
/// from multi-phase orchestrators that merely guard each phase with `if (flag)`.
fn countCallerNonLeafCalls(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    c_abi_policy: CAbiPolicy,
    in_cold: bool,
    nonleaf_calls: *u16,
    has_indirect: *bool,
    memo: *LeafMemo,
) void {
    if (has_indirect.* or nonleaf_calls.* > MAX_LEAF_FAST_PATH_NONLEAF_CALLS) return;
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        if (has_indirect.* or nonleaf_calls.* > MAX_LEAF_FAST_PATH_NONLEAF_CALLS) return;
        const bi = @backingInt(inst);
        switch (tags[bi]) {
            .memcpy, .memmove, .memset, .memset_safe => {
                if (!in_cold) nonleaf_calls.* +|= 1;
            },
            .call, .call_never_tail, .call_never_inline, .call_always_tail => {
                if (in_cold) continue;
                if (air.typeOfIndex(inst, ip).toIntern() == .noreturn_type) continue;
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |callee_ip| {
                    if (tags[bi] == .call and calleeWillInlineToLeaf(zcu, self_func, callee_ip, c_abi_policy, memo)) {
                        continue;
                    }
                    nonleaf_calls.* +|= 1;
                } else {
                    has_indirect.* = true;
                    nonleaf_calls.* +|= 1;
                }
            },
            .block, .loop => countCallerNonLeafCalls(zcu, self_func, air, air.unwrapBlock(inst).body, c_abi_policy, in_cold, nonleaf_calls, has_indirect, memo),
            .dbg_inline_block => countCallerNonLeafCalls(zcu, self_func, air, air.unwrapDbgBlock(inst).body, c_abi_policy, in_cold, nonleaf_calls, has_indirect, memo),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                const cold = condBrArmCold(zcu, air, inst, in_cold);
                countCallerNonLeafCalls(zcu, self_func, air, cb.then_body, c_abi_policy, cold.then_cold, nonleaf_calls, has_indirect, memo);
                countCallerNonLeafCalls(zcu, self_func, air, cb.else_body, c_abi_policy, cold.else_cold, nonleaf_calls, has_indirect, memo);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    const case_cold = switchArmCold(zcu, air, sw.getHint(case.idx), case.body, in_cold);
                    countCallerNonLeafCalls(zcu, self_func, air, case.body, c_abi_policy, case_cold, nonleaf_calls, has_indirect, memo);
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    const else_cold = switchArmCold(zcu, air, sw.getElseHint(), eb, in_cold);
                    countCallerNonLeafCalls(zcu, self_func, air, eb, c_abi_policy, else_cold, nonleaf_calls, has_indirect, memo);
                }
            },
            .@"try", .try_cold => countCallerNonLeafCalls(zcu, self_func, air, air.unwrapTry(inst).else_body, c_abi_policy, true, nonleaf_calls, has_indirect, memo),
            .try_ptr, .try_ptr_cold => countCallerNonLeafCalls(zcu, self_func, air, air.unwrapTryPtr(inst).else_body, c_abi_policy, true, nonleaf_calls, has_indirect, memo),
            else => {},
        }
    }
}

/// Returns true when the caller is a compact leaf fast-path function: it has a non-cold
/// zero-call path from entry to return (allowing pure-leaf inlineable helpers), no indirect
/// calls on non-cold paths, and at most `MAX_LEAF_FAST_PATH_NONLEAF_CALLS` slow-path calls.
/// Inlining non-tiny out-of-line slow paths into such callers forces callee-saved pushes
/// and stack spills onto every fast-path invocation, so they are kept out-of-line.
fn callerHasLeafFastPath(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    c_abi_policy: CAbiPolicy,
) bool {
    var memo: LeafMemo = .{};
    var nonleaf_calls: u16 = 0;
    var has_indirect = false;
    countCallerNonLeafCalls(zcu, self_func, air, air.getMainBody(), c_abi_policy, false, &nonleaf_calls, &has_indirect, &memo);
    if (has_indirect or nonleaf_calls == 0 or nonleaf_calls > MAX_LEAF_FAST_PATH_NONLEAF_CALLS) return false;
    var block_stack: [32]FastPathBlockState = undefined;
    var stack_len: usize = 0;
    return bodyHasZeroCallPathToRet(zcu, self_func, air, air.getMainBody(), c_abi_policy, &block_stack, &stack_len, &memo);
}

const InlineCtx = struct {
    zcu: *Zcu,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    remaining_budget: usize,
    remaining_tiny_budget: usize,
    remaining_trivial_inlines: usize,
    remaining_stack_bytes: u32,
    const_arg_loop_inlines: u8,
    c_abi_policy: CAbiPolicy,
    caller_has_leaf_fast_path: bool,
    caller_calls_returns_twice: bool,
    log_stats: bool,
    stats_total: u64,
    stats_c_cc: u64,
    stats_single_caller: u64,
    stats_indirect: u64,
    stats_atomic: u64,
    stack: [MAX_INLINE_DEPTH + MAX_TINY_LEAF_EXTRA_DEPTH + 1]InternPool.Index,

    fn inStack(ctx: *const InlineCtx, depth: usize, func_index: InternPool.Index) bool {
        for (ctx.stack[0 .. depth + 1]) |f| {
            if (f == func_index) return true;
        }
        return false;
    }

    /// Returns true strictly when `ref` is an interned compile-time integer constant
    /// (excluding `bool`, `null`, enums, and `undef`). Used for bounded const-length
    /// specialization of small static loop helpers without firing on `false`/`null` flags.
    fn isConstIntArg(ctx: *const InlineCtx, ref: Air.Inst.Ref) bool {
        const ip = &ctx.zcu.intern_pool;
        const ip_idx = ref.toInterned() orelse return false;
        if (ip_idx == .undef or ip_idx == .unreachable_value or ip.isUndef(ip_idx)) return false;
        return ip.indexToKey(ip_idx) == .int;
    }

    /// Returns true if `ref` is a compile-time constant scalar (int/enum/bool) or a slice
    /// with a compile-time-known length (interned slice, `array_to_slice`, or `.slice` with
    /// constant length, optionally wrapped in `ptr_cast`/`bit_cast`).
    fn isConstScalarOrSliceLenArg(ctx: *const InlineCtx, ref: Air.Inst.Ref) bool {
        const zcu = ctx.zcu;
        const ip = &zcu.intern_pool;
        var cur = ref;
        var steps: u32 = 0;
        while (steps < 4) : (steps += 1) {
            if (cur.toInterned()) |ip_idx| {
                if (ip_idx == .undef or ip_idx == .unreachable_value or ip.isUndef(ip_idx)) return false;
                if (ip_idx == .bool_true or ip_idx == .bool_false) return true;
                return switch (ip.indexToKey(ip_idx)) {
                    .int, .enum_tag, .slice => true,
                    else => false,
                };
            }
            const idx = cur.toIndexAllowNone() orelse return false;
            const tag = ctx.air.instructions.items(.tag)[@backingInt(idx)];
            switch (tag) {
                .array_to_slice => return true,
                .slice => {
                    const extra = ctx.air.extraData(Air.Bin, ctx.air.instructions.items(.data)[@backingInt(idx)].ty_pl.payload).data;
                    const len_ip = extra.rhs.toInterned() orelse return false;
                    return len_ip != .undef and len_ip != .unreachable_value and !ip.isUndef(len_ip);
                },
                .ptr_cast, .bit_cast => {
                    const ty_op = ctx.air.instructions.items(.data)[@backingInt(idx)].ty_op;
                    const dst_ty = ty_op.ty;
                    const src_ty = ctx.air.typeOf(ty_op.operand, ip);
                    if (dst_ty.zigTypeTag(zcu) == .pointer and dst_ty.ptrSize(zcu) == .slice and
                        src_ty.zigTypeTag(zcu) == .pointer and src_ty.ptrSize(zcu) == .slice and
                        dst_ty.childType(zcu).toIntern() == src_ty.childType(zcu).toIntern())
                    {
                        cur = ty_op.operand;
                        continue;
                    }
                    return false;
                },
                else => return false,
            }
        }
        return false;
    }

    fn isLocalAllocPtrArg(ctx: *const InlineCtx, ref: Air.Inst.Ref) bool {
        var cur = ref;
        var hops: usize = 0;
        while (hops < 6) : (hops += 1) {
            const idx = cur.toIndexAllowNone() orelse return false;
            const bi = @backingInt(idx);
            const tag = ctx.air.instructions.items(.tag)[bi];
            switch (tag) {
                .alloc => return true,
                .ptr_cast,
                .bit_cast,
                .wrap_optional,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => cur = ctx.air.instructions.items(.data)[bi].ty_op.operand,
                .struct_field_ptr => {
                    const extra = ctx.air.extraData(Air.StructField, ctx.air.instructions.items(.data)[bi].ty_pl.payload).data;
                    cur = extra.struct_operand;
                },
                else => return false,
            }
        }
        return false;
    }

    /// Returns true if `cached` directly or transitively (within `max_hops`) calls an indirect
    /// call or opaque allocator/free function (e.g. `Allocator.alignedAlloc`, `free`, `remap`).
    fn callsAllocOrIndirect(ctx: *const InlineCtx, cached: *const CachedAir, max_hops: u8) bool {
        if (cached.has_indirect_call) return true;
        if (max_hops == 0) return false;
        const io = ctx.zcu.comp.io;
        const ip = &ctx.zcu.intern_pool;
        for (cached.direct_callees) |callee_ip| {
            // Noreturn helpers (e.g. `std.debug.panic*` calling `@returnAddress()`) are
            // safety/abort paths, never allocator wrappers.
            if (ip.indexToKey(callee_ip) == .func) {
                const fty = ip.indexToKey(ip.indexToKey(callee_ip).func.ty);
                if (fty == .func_type and fty.func_type.return_type == .noreturn_type) continue;
            }
            const entry = ctx.zcu.zest_inline_cache.getEntry(io, callee_ip) orelse continue;
            switch (entry) {
                .opaque_alloc => return true,
                .not_inlineable => {},
                .inlineable => |sub| {
                    if (ctx.callsAllocOrIndirect(sub, max_hops - 1)) return true;
                },
            }
        }
        return false;
    }

    /// Scans `arg_param_indices` in ONE pass to summarize constant-int, constant-scalar/slice-len,
    /// interned-constant, and local-`&alloc`-pointer argument features for `inline_cost.decideInline`.
    fn scanArgFeatures(
        ctx: *const InlineCtx,
        call_args: []const Air.Inst.Ref,
        param_indices: []const u32,
    ) ArgFeatures {
        var f: ArgFeatures = .{};
        for (param_indices) |param_idx| {
            const arg_ref = call_args[param_idx];
            if (arg_ref.toInterned() != null) {
                f.has_any_interned = true;
                if (!f.has_const_int and ctx.isConstIntArg(arg_ref)) {
                    f.has_const_int = true;
                    f.has_const_scalar_or_slice_len = true;
                } else if (!f.has_const_scalar_or_slice_len and ctx.isConstScalarOrSliceLenArg(arg_ref)) {
                    f.has_const_scalar_or_slice_len = true;
                }
            } else {
                if (!f.has_const_scalar_or_slice_len and ctx.isConstScalarOrSliceLenArg(arg_ref)) {
                    f.has_const_scalar_or_slice_len = true;
                }
                if (!f.has_local_alloc_ptr and ctx.isLocalAllocPtrArg(arg_ref)) {
                    f.has_local_alloc_ptr = true;
                }
            }
        }
        return f;
    }

    fn inlineBody(
        ctx: *InlineCtx,
        body: []const Air.Inst.Index,
        depth: usize,
        sc_depth: usize,
        loop_ctx: LoopContext,
        site_heat: SiteHeat,
        phase: InlinePhase,
    ) Allocator.Error!void {
        // Copy body indices because inlining appends to `air.extra` and may reallocate it.
        const body_copy = try ctx.gpa.dupe(Air.Inst.Index, body);
        defer ctx.gpa.free(body_copy);

        const io = ctx.zcu.comp.io;
        const ip = &ctx.zcu.intern_pool;

        for (body_copy) |inst| {
            ctx.air.instructions = ctx.air_instructions.slice();
            const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
            switch (tag) {
                .call => {
                    if (depth >= MAX_INLINE_DEPTH + MAX_TINY_LEAF_EXTRA_DEPTH) continue;
                    const call = ctx.air.unwrapCall(inst);
                    const callee_func_index = call.callee.toInterned() orelse continue;
                    if (ctx.inStack(depth, callee_func_index)) continue;

                    const lookup = ctx.zcu.zest_inline_cache.lookupForInline(io, callee_func_index) orelse continue;
                    const cached = lookup.cached;
                    if (!ctx.c_abi_policy.allowsCallee(cached.is_c_cc, cached.is_pic_or_dyn, lookup.export_linkage)) continue;
                    if (call.args.len != cached.call_arg_count) continue;
                    if (ctx.air.typeOfIndex(inst, ip).toIntern() != cached.ret_ty) continue;

                    // Fast cheap pre-filter before running DAG leaf checks or scanning call args.
                    const pre = inline_cost.classifySitePreCheck(.{
                        .depth = depth,
                        .loop_ctx = loop_ctx,
                        .site_heat = site_heat,
                        .phase = phase,
                        .caller_has_leaf_fast_path = ctx.caller_has_leaf_fast_path,
                        .caller_calls_returns_twice = ctx.caller_calls_returns_twice,
                        .remaining_stack_bytes = ctx.remaining_stack_bytes,
                        .is_single_caller = lookup.is_single_caller,
                        .export_linkage = lookup.export_linkage,
                        .callee_is_pic_or_dyn = cached.is_pic_or_dyn,
                        .callee_is_error_union_ret = cached.is_error_union_ret,
                        .callee_has_large_switch = cached.has_large_switch,
                        .callee_has_loop = cached.has_loop,
                        .callee_has_any_call = cached.has_any_call,
                        .callee_stack_frame_bytes = cached.stack_frame_bytes,
                        .callee_hot_call_count = cached.hot_call_count,
                        .callee_non_dbg_len = cached.non_dbg_len,
                        .callee_arg_param_count = cached.arg_param_indices.len,
                    });
                    if (!pre.pass) continue;

                    const is_pure_leaf = !cached.has_hot_call and !cached.has_indirect_call;
                    const is_effectively_leaf = is_pure_leaf or blk_el: {
                        var leaf_visits: u8 = MAX_LEAF_CHECK_VISITS;
                        var leaf_memo: LeafMemo = .{};
                        break :blk_el cachedIsEffectivelyLeaf(ctx.zcu, cached, ctx.c_abi_policy, MAX_CONST_ARG_INLINE_INSTS, 4, &leaf_visits, &leaf_memo);
                    };

                    // Single pass over `cached.arg_param_indices` (replaces 3 redundant loops).
                    const arg_features = ctx.scanArgFeatures(call.args, cached.arg_param_indices);
                    const calls_alloc_hop1 = if (!pre.is_tiny and !pre.is_tiny_guarded_loop)
                        ctx.callsAllocOrIndirect(cached, 1)
                    else
                        false;
                    const calls_alloc_hop2 = if (cached.is_error_union_ret and !cached.has_loop and (lookup.is_single_caller or (!pre.is_tiny and !is_pure_leaf)))
                        ctx.callsAllocOrIndirect(cached, 2)
                    else
                        false;

                    const outcome = inline_cost.decideInline(.{
                        .depth = depth,
                        .sc_depth = sc_depth,
                        .loop_ctx = loop_ctx,
                        .site_heat = site_heat,
                        .phase = phase,
                        .caller_has_leaf_fast_path = ctx.caller_has_leaf_fast_path,
                        .caller_calls_returns_twice = ctx.caller_calls_returns_twice,
                        .remaining_budget = ctx.remaining_budget,
                        .remaining_tiny_budget = ctx.remaining_tiny_budget,
                        .remaining_trivial_inlines = ctx.remaining_trivial_inlines,
                        .remaining_stack_bytes = ctx.remaining_stack_bytes,
                        .const_arg_loop_inlines = ctx.const_arg_loop_inlines,
                        .c_abi_policy = ctx.c_abi_policy,
                        .callee_is_c_cc = cached.is_c_cc,
                        .callee_is_pic_or_dyn = cached.is_pic_or_dyn,
                        .export_linkage = lookup.export_linkage,
                        .is_single_caller = lookup.is_single_caller,
                        .non_dbg_len = cached.non_dbg_len,
                        .hot_non_dbg_len = cached.hot_non_dbg_len,
                        .arg_param_count = cached.arg_param_indices.len,
                        .stack_frame_bytes = cached.stack_frame_bytes,
                        .hot_call_count = cached.hot_call_count,
                        .has_loop = cached.has_loop,
                        .has_any_call = cached.has_any_call,
                        .has_hot_call = cached.has_hot_call,
                        .has_indirect_call = cached.has_indirect_call,
                        .has_large_switch = cached.has_large_switch,
                        .is_error_union_ret = cached.is_error_union_ret,
                        .is_effectively_leaf = is_effectively_leaf,
                        .calls_alloc_or_indirect_hop1 = calls_alloc_hop1,
                        .calls_alloc_or_indirect_hop2 = calls_alloc_hop2,
                        .args = arg_features,
                    });
                    if (outcome.decision == .skip) continue;

                    var types_ok = true;
                    for (cached.arg_param_indices, cached.arg_types) |param_idx, expected_ty| {
                        if (ctx.air.typeOf(call.args[param_idx], ip).toIntern() != expected_ty) {
                            types_ok = false;
                            break;
                        }
                    }
                    if (!types_ok) continue;

                    const args_copy = try ctx.gpa.dupe(Air.Inst.Ref, call.args);
                    defer ctx.gpa.free(args_copy);

                    try ctx.spliceCallee(inst, args_copy, cached);
                    if (ctx.log_stats) {
                        ctx.stats_total += 1;
                        if (cached.is_c_cc) ctx.stats_c_cc += 1;
                        if (outcome.used_single_caller_override) ctx.stats_single_caller += 1;
                        if (cached.has_indirect_call) ctx.stats_indirect += 1;
                        if (cached.has_atomic) ctx.stats_atomic += 1;
                    }
                    ctx.remaining_stack_bytes -= cached.stack_frame_bytes;
                    if (outcome.decision == .trivial_leaf) {
                        ctx.remaining_trivial_inlines -= 1;
                    } else if (outcome.budget_cost <= ctx.remaining_budget) {
                        ctx.remaining_budget -= outcome.budget_cost;
                    } else {
                        ctx.remaining_tiny_budget -= cached.non_dbg_len;
                    }

                    if (outcome.count_small_const_arg_loop) {
                        ctx.const_arg_loop_inlines +|= 1;
                    }
                    // Recurse into the newly inlined `.block` body for nested inlining (A -> B -> C).
                    ctx.air.instructions = ctx.air_instructions.slice();
                    ctx.stack[depth + 1] = callee_func_index;
                    const next_sc_depth = if (outcome.used_single_caller_override) sc_depth + 1 else sc_depth;
                    try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth + 1, next_sc_depth, loop_ctx, site_heat, phase);
                },
                .block => try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth, sc_depth, loop_ctx, site_heat, phase),
                .loop => try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth, sc_depth, loop_ctx.enter(.real), site_heat, phase),
                .dbg_inline_block => try ctx.inlineBody(ctx.air.unwrapDbgBlock(inst).body, depth, sc_depth, loop_ctx, site_heat, phase),
                .cond_br => {
                    const cb = ctx.air.unwrapCondBr(inst);
                    const cold = condBrArmCold(ctx.zcu, ctx.air, inst, site_heat.isCold());
                    const else_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                    defer ctx.gpa.free(else_copy);
                    try ctx.inlineBody(cb.then_body, depth, sc_depth, loop_ctx, site_heat.enterBranchArm(cold.then_cold), phase);
                    try ctx.inlineBody(else_copy, depth, sc_depth, loop_ctx, site_heat.enterBranchArm(cold.else_cold), phase);
                },
                .switch_br, .loop_switch_br => {
                    const sw = ctx.air.unwrapSwitch(inst);
                    const SwitchArm = struct {
                        body: []Air.Inst.Index,
                        cold: bool,
                    };
                    var arms: std.ArrayListUnmanaged(SwitchArm) = .empty;
                    defer {
                        for (arms.items) |arm| ctx.gpa.free(arm.body);
                        arms.deinit(ctx.gpa);
                    }
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try arms.append(ctx.gpa, .{
                            .body = try ctx.gpa.dupe(Air.Inst.Index, case.body),
                            .cold = switchArmCold(ctx.zcu, ctx.air, sw.getHint(case.idx), case.body, site_heat.isCold()),
                        });
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) {
                        try arms.append(ctx.gpa, .{
                            .body = try ctx.gpa.dupe(Air.Inst.Index, eb),
                            .cold = switchArmCold(ctx.zcu, ctx.air, sw.getElseHint(), eb, site_heat.isCold()),
                        });
                    }
                    // A 2-state `loop_switch_br` with no `else` arm is typically an acyclic
                    // goto-cleanup state machine (`.synthetic`), whereas larger `loop_switch_br`s
                    // are genuine interpreter/dispatch loops (`.real`).
                    const next_loop_ctx: LoopContext = if (tag == .loop_switch_br)
                        loop_ctx.enter(if (sw.cases_len > 2 or eb.len > 0) .real else .synthetic)
                    else
                        loop_ctx;
                    for (arms.items) |arm| {
                        try ctx.inlineBody(arm.body, depth, sc_depth, next_loop_ctx, site_heat.enterBranchArm(arm.cold), phase);
                    }
                },
                .@"try", .try_cold => try ctx.inlineBody(ctx.air.unwrapTry(inst).else_body, depth, sc_depth, loop_ctx, .cold, phase),
                .try_ptr, .try_ptr_cold => try ctx.inlineBody(ctx.air.unwrapTryPtr(inst).else_body, depth, sc_depth, loop_ctx, .cold, phase),
                else => {},
            }
        }
    }

    fn spliceCallee(
        ctx: *InlineCtx,
        call_inst: Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        cached: *const CachedAir,
    ) Allocator.Error!void {
        const inst_map = try ctx.gpa.alloc(Air.Inst.Ref, cached.air.instructions.len);
        defer ctx.gpa.free(inst_map);
        @memset(inst_map, .none);

        // Pass 1: Pre-allocate fresh caller instruction indices for every reachable callee inst.
        var next_arg: usize = 0;
        try ctx.allocForCalleeBody(&cached.air, cached.air.getMainBody(), call_args, cached.arg_param_indices, &next_arg, inst_map);

        // Pass 2: Clone and remap all instructions and control-flow bodies.
        const new_block_payload = try ctx.cloneBodyAsBlock(cached, cached.air.getMainBody(), call_inst, inst_map);

        // Overwrite `call_inst` in-place with `.block`.
        ctx.air_instructions.items(.tag)[@backingInt(call_inst)] = .block;
        ctx.air_instructions.items(.data)[@backingInt(call_inst)] = .{
            .ty_pl = .{
                .ty = Type.fromInterned(cached.ret_ty),
                .payload = new_block_payload,
            },
        };
        ctx.air.instructions = ctx.air_instructions.slice();
    }

    fn allocForCalleeBody(
        ctx: *InlineCtx,
        callee_air: *const Air,
        body: []const Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        arg_param_indices: []const u32,
        next_arg: *usize,
        inst_map: []Air.Inst.Ref,
    ) Allocator.Error!void {
        const ctags = callee_air.instructions.items(.tag);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg => {
                    const param_idx = arg_param_indices[next_arg.*];
                    inst_map[ci] = call_args[param_idx];
                    next_arg.* += 1;
                },
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    inst_map[ci] = .none;
                },
                else => {
                    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                    try ctx.air_instructions.append(ctx.gpa, .{
                        .tag = switch (ctag) {
                            .ret, .ret_safe, .ret_load => .br,
                            .ret_ptr => .alloc,
                            .dbg_inline_block => .block,
                            else => ctag,
                        },
                        .data = undefined,
                    });
                    inst_map[ci] = new_idx.toRef();

                    switch (ctag) {
                        .block, .loop => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapBlock(cinst).body, call_args, arg_param_indices, next_arg, inst_map),
                        .dbg_inline_block => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapDbgBlock(cinst).body, call_args, arg_param_indices, next_arg, inst_map),
                        .cond_br => {
                            const cb = callee_air.unwrapCondBr(cinst);
                            try ctx.allocForCalleeBody(callee_air, cb.then_body, call_args, arg_param_indices, next_arg, inst_map);
                            try ctx.allocForCalleeBody(callee_air, cb.else_body, call_args, arg_param_indices, next_arg, inst_map);
                        },
                        .switch_br, .loop_switch_br => {
                            const sw = callee_air.unwrapSwitch(cinst);
                            var it = sw.iterateCases();
                            while (it.next()) |case| {
                                try ctx.allocForCalleeBody(callee_air, case.body, call_args, arg_param_indices, next_arg, inst_map);
                            }
                            const eb = it.elseBody();
                            if (eb.len > 0) try ctx.allocForCalleeBody(callee_air, eb, call_args, arg_param_indices, next_arg, inst_map);
                        },
                        .@"try", .try_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTry(cinst).else_body, call_args, arg_param_indices, next_arg, inst_map),
                        .try_ptr, .try_ptr_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTryPtr(cinst).else_body, call_args, arg_param_indices, next_arg, inst_map),
                        else => {},
                    }
                },
            }
        }
    }

    fn remapRef(inst_map: []const Air.Inst.Ref, ref: Air.Inst.Ref) Air.Inst.Ref {
        const idx = ref.toIndexAllowNone() orelse return ref;
        const mapped = inst_map[@backingInt(idx)];
        assert(mapped != .none);
        return mapped;
    }

    fn remapIdx(inst_map: []const Air.Inst.Ref, idx: Air.Inst.Index) Air.Inst.Index {
        const mapped = inst_map[@backingInt(idx)];
        return mapped.toIndex().?;
    }

    fn cloneBody(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
    ) Allocator.Error!void {
        const callee_air = &cached.air;
        const ctags = callee_air.instructions.items(.tag);
        const cdatas = callee_air.instructions.items(.data);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg, .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
                .ret_load => {
                    const mapped_ptr = remapRef(inst_map, cdatas[ci].un_op);
                    const br_val: Air.Inst.Ref = if (cached.ret_opv) |opv|
                        Air.internedToRef(opv)
                    else blk: {
                        const load_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                        try ctx.air_instructions.append(ctx.gpa, .{
                            .tag = .load,
                            .data = .{ .ty_op = .{
                                .ty = Type.fromInterned(cached.ret_ty),
                                .operand = mapped_ptr,
                            } },
                        });
                        try out.append(ctx.gpa, load_idx);
                        break :blk load_idx.toRef();
                    };
                    const br_idx = inst_map[ci].toIndex().?;
                    ctx.air_instructions.items(.data)[@backingInt(br_idx)] = .{ .br = .{
                        .block_inst = call_inst,
                        .operand = br_val,
                    } };
                    try out.append(ctx.gpa, br_idx);
                    continue;
                },
                else => {},
            }
            const new_idx = inst_map[ci].toIndex().?;
            const new_data = try ctx.cloneInstData(cached, cinst, call_inst, inst_map);
            ctx.air_instructions.items(.data)[@backingInt(new_idx)] = new_data;
            try out.append(ctx.gpa, new_idx);
        }
    }

    fn cloneBodyAsBlock(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!u32 {
        var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_body.deinit(ctx.gpa);
        try ctx.cloneBody(cached, body, call_inst, inst_map, &new_body);
        return try air_rewrite.appendBlockExtra(ctx.gpa, ctx.air, new_body.items);
    }

    fn cloneInstData(
        ctx: *InlineCtx,
        cached: *const CachedAir,
        cinst: Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!Air.Inst.Data {
        const callee_air = &cached.air;
        const ip = &ctx.zcu.intern_pool;
        const ctag = callee_air.instructions.items(.tag)[@backingInt(cinst)];
        const cdata = callee_air.instructions.items(.data)[@backingInt(cinst)];

        switch (ctag) {
            .ret, .ret_safe => {
                return .{ .br = .{
                    .block_inst = call_inst,
                    .operand = remapRef(inst_map, cdata.un_op),
                } };
            },

            .br, .switch_dispatch => {
                return .{ .br = .{
                    .block_inst = remapIdx(inst_map, cdata.br.block_inst),
                    .operand = remapRef(inst_map, cdata.br.operand),
                } };
            },

            .repeat => {
                return .{ .repeat = .{
                    .loop_inst = remapIdx(inst_map, cdata.repeat.loop_inst),
                } };
            },

            .block, .loop => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .dbg_inline_block => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapDbgBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .@"try", .try_cold => {
                const payload = try ctx.cloneBodyAsBlock(cached, callee_air.unwrapTry(cinst).else_body, call_inst, inst_map);
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = payload,
                } };
            },

            .try_ptr, .try_ptr_cold => {
                const tr = callee_air.unwrapTryPtr(cinst);
                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(cached, tr.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, tr.error_union_ptr)));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .cond_br => {
                const header = callee_air.extraData(Air.CondBr, cdata.pl_op.payload);
                const cb = callee_air.unwrapCondBr(cinst);
                var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_then.deinit(ctx.gpa);
                try ctx.cloneBody(cached, cb.then_body, call_inst, inst_map, &new_then);

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(cached, cb.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then.items.len + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendAssumeCapacity(@bitCast(header.data.branch_hints));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .switch_br, .loop_switch_br => {
                const sw = callee_air.unwrapSwitch(cinst);
                const cases_len = sw.cases_len;
                const hint_bag_count = @divCeil(cases_len + 1, 10);
                const hints = callee_air.extra.items[sw.branch_hints_start..][0..hint_bag_count];

                const BuiltCase = struct {
                    items: []const Air.Inst.Ref,
                    ranges: []const [2]Air.Inst.Ref,
                    body: std.ArrayListUnmanaged(Air.Inst.Index),
                };
                const built_cases = try ctx.gpa.alloc(BuiltCase, cases_len);
                var built_count: usize = 0;
                defer {
                    for (built_cases[0..built_count]) |*bc| bc.body.deinit(ctx.gpa);
                    ctx.gpa.free(built_cases);
                }

                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    errdefer nb.deinit(ctx.gpa);
                    try ctx.cloneBody(cached, case.body, call_inst, inst_map, &nb);
                    built_cases[built_count] = .{
                        .items = case.items,
                        .ranges = case.ranges,
                        .body = nb,
                    };
                    built_count += 1;
                }

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                const eb = it.elseBody();
                if (eb.len > 0) {
                    try ctx.cloneBody(cached, eb, call_inst, inst_map, &new_else);
                }

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.append(ctx.gpa, cases_len);
                try ctx.air.extra.append(ctx.gpa, @intCast(new_else.items.len));
                try ctx.air.extra.appendSlice(ctx.gpa, hints);
                for (built_cases) |bc| {
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.items.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.ranges.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.body.items.len));
                    for (bc.items) |item| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, item)));
                    }
                    for (bc.ranges) |r| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[0])));
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[1])));
                    }
                    try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(bc.body.items));
                }
                try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .add,
            .add_safe,
            .add_optimized,
            .add_wrap,
            .add_sat,
            .sub,
            .sub_safe,
            .sub_optimized,
            .sub_wrap,
            .sub_sat,
            .mul,
            .mul_safe,
            .mul_optimized,
            .mul_wrap,
            .mul_sat,
            .div_float,
            .div_float_optimized,
            .div_trunc,
            .div_trunc_optimized,
            .div_floor,
            .div_floor_optimized,
            .div_exact,
            .div_exact_optimized,
            .div_ceil,
            .div_ceil_optimized,
            .rem,
            .rem_optimized,
            .mod,
            .mod_optimized,
            .bit_and,
            .bit_or,
            .xor,
            .cmp_lt,
            .cmp_lt_optimized,
            .cmp_lte,
            .cmp_lte_optimized,
            .cmp_eq,
            .cmp_eq_optimized,
            .cmp_gte,
            .cmp_gte_optimized,
            .cmp_gt,
            .cmp_gt_optimized,
            .cmp_neq,
            .cmp_neq_optimized,
            .store,
            .store_safe,
            .array_elem_val,
            .slice_elem_val,
            .ptr_elem_val,
            .shl,
            .shl_exact,
            .shl_sat,
            .shr,
            .shr_exact,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .set_union_tag,
            .min,
            .max,
            .memset,
            .memset_safe,
            .memcpy,
            .memmove,
            .legalize_vec_elem_val,
            => {
                return .{ .bin_op = .{
                    .lhs = remapRef(inst_map, cdata.bin_op.lhs),
                    .rhs = remapRef(inst_map, cdata.bin_op.rhs),
                } };
            },

            .not,
            .bit_cast,
            .bit_cast_safe,
            .ptr_cast,
            .ptr_from_int,
            .int_from_ptr,
            .error_cast,
            .error_from_int,
            .int_from_error,
            .union_from_enum,
            .load,
            .fpext,
            .fptrunc,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .optional_payload,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .wrap_optional,
            .unwrap_errunion_payload,
            .unwrap_errunion_err,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .wrap_errunion_payload,
            .wrap_errunion_err,
            .slice_ptr,
            .slice_len,
            .ptr_slice_len_ptr,
            .ptr_slice_ptr_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .array_to_slice,
            .array_to_vector,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .float_from_int,
            .get_union_tag,
            .clz,
            .ctz,
            .popcount,
            .byte_swap,
            .bit_reverse,
            .splat,
            .error_set_has_value,
            .addrspace_cast,
            .abs,
            => {
                return .{ .ty_op = .{
                    .ty = cdata.ty_op.ty,
                    .operand = remapRef(inst_map, cdata.ty_op.operand),
                } };
            },

            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .is_named_enum_value,
            .tag_name,
            .error_name,
            .sqrt,
            .sin,
            .cos,
            .tan,
            .exp,
            .exp2,
            .log,
            .log2,
            .log10,
            .floor,
            .ceil,
            .round,
            .trunc_float,
            .neg,
            .neg_optimized,
            .cmp_lte_errors_len,
            => {
                return .{ .un_op = remapRef(inst_map, cdata.un_op) };
            },

            .alloc,
            .ret_ptr,
            .breakpoint,
            .wasm_memory_size,
            .runtime_nav_ptr,
            .work_item_id,
            .work_group_size,
            .work_group_id,
            .trap,
            .unreach,
            => return cdata,

            .add_with_overflow,
            .sub_with_overflow,
            .mul_with_overflow,
            .shl_with_overflow,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .slice,
            => {
                const bin = callee_air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .select, .mul_add, .legalize_vec_store_elem => {
                const bin = callee_air.extraData(Air.Bin, cdata.pl_op.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .call, .call_never_tail, .call_never_inline => {
                const call = callee_air.unwrapCall(cinst);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + call.args.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(call.args.len));
                for (call.args) |arg_ref| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, arg_ref)));
                }
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .cmp_vector, .cmp_vector_optimized => {
                const old_p = cdata.ty_pl.payload;
                const lhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const rhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const op_raw: u32 = callee_air.extra.items[old_p + 2];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, rhs)));
                ctx.air.extra.appendAssumeCapacity(op_raw);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .aggregate_init => {
                const len = @as(usize, @intCast(cdata.ty_pl.ty.arrayLenIp(ip)));
                const elems: []const Air.Inst.Ref = @ptrCast(callee_air.extra.items[cdata.ty_pl.payload..][0..len]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, len);
                for (elems) |e| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, e)));
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .union_init => {
                const old_p = cdata.ty_pl.payload;
                const field_index = callee_air.extra.items[old_p];
                const init_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(field_index);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, init_ref)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len, .field_parent_ptr => {
                const old_p = cdata.ty_pl.payload;
                const op_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const field_index = callee_air.extra.items[old_p + 1];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, op_ref)));
                ctx.air.extra.appendAssumeCapacity(field_index);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .reduce, .reduce_optimized => {
                return .{ .reduce = .{
                    .operand = remapRef(inst_map, cdata.reduce.operand),
                    .operation = cdata.reduce.operation,
                } };
            },

            .prefetch => {
                var pf = cdata.prefetch;
                pf.ptr = remapRef(inst_map, pf.ptr);
                return .{ .prefetch = pf };
            },

            .atomic_load => {
                var al = cdata.atomic_load;
                al.ptr = remapRef(inst_map, al.ptr);
                return .{ .atomic_load = al };
            },

            .cmpxchg_strong, .cmpxchg_weak => {
                const cx = callee_air.extraData(Air.Cmpxchg, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 4);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, cx.ptr)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, cx.expected_value)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, cx.new_value)));
                ctx.air.extra.appendAssumeCapacity(cx.flags);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .atomic_rmw => {
                const rmw = callee_air.extraData(Air.AtomicRmw, cdata.pl_op.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, rmw.operand)));
                ctx.air.extra.appendAssumeCapacity(rmw.flags);
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .wasm_memory_grow => {
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = cdata.pl_op.payload,
                } };
            },

            else => unreachable, // Excluded by `isTagCloneableForInline` or skipped above.
        }
    }
};

test "InlineCache: markPartialFlush clears single_callers and gates isSingleCaller/lookupForInline" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    var cache: InlineCache = .empty;
    defer cache.deinit(gpa);

    const func_idx: InternPool.Index = @fromBackingInt(42);
    const nav_idx: InternPool.Nav.Index = @fromBackingInt(7);
    const dummy = try gpa.create(CachedAir);
    dummy.* = .{
        .air = .{ .instructions = .empty, .extra = .empty },
        .non_dbg_len = 200,
        .hot_non_dbg_len = 200,
        .call_arg_count = 0,
        .arg_param_indices = &.{},
        .arg_types = &.{},
        .ret_ty = .void_type,
        .ret_opv = null,
        .has_indirect_call = false,
        .has_any_call = false,
        .has_hot_call = false,
        .has_noninlineable_hot_call = false,
        .has_large_switch = false,
        .hot_call_count = 0,
        .stack_frame_bytes = 0,
        .has_loop = false,
        .is_error_union_ret = false,
        .owner_nav = nav_idx,
        .is_c_cc = true,
        .is_pic_or_dyn = false,
        .has_atomic = false,
        .direct_callees = &.{},
    };
    try cache.all_allocs.append(gpa, dummy);
    try cache.entries.put(gpa, func_idx, .{ .inlineable = dummy });
    try cache.single_callers.put(gpa, func_idx, {});

    // Before partial flush: single-caller status is visible.
    try testing.expect(cache.isSingleCaller(io, func_idx));
    const pre = cache.lookupForInline(io, func_idx).?;
    try testing.expect(pre.is_single_caller);

    // Even if saw_partial_flush flips before clearing, lookups MUST reject single-caller.
    cache.saw_partial_flush.store(true, .release);
    try testing.expect(!cache.isSingleCaller(io, func_idx));
    try testing.expect(!cache.lookupForInline(io, func_idx).?.is_single_caller);

    // markPartialFlush also empties the map so stale entries cannot linger.
    cache.saw_partial_flush.store(false, .release);
    cache.markPartialFlush(io, gpa);
    try testing.expect(cache.saw_partial_flush.load(.acquire));
    try testing.expectEqual(@as(usize, 0), cache.single_callers.count());
    try testing.expect(!cache.isSingleCaller(io, func_idx));
    try testing.expect(!cache.lookupForInline(io, func_idx).?.is_single_caller);
}

test "isReturnsTwiceName covers standard and platform variants" {
    const testing = std.testing;
    try testing.expect(isReturnsTwiceName("setjmp"));
    try testing.expect(isReturnsTwiceName("_setjmp"));
    try testing.expect(isReturnsTwiceName("_setjmp3"));
    try testing.expect(isReturnsTwiceName("_setjmpex"));
    try testing.expect(isReturnsTwiceName("qsetjmp"));
    try testing.expect(isReturnsTwiceName("sigsetjmp"));
    try testing.expect(isReturnsTwiceName("__sigsetjmp"));
    try testing.expect(isReturnsTwiceName("c.swapcontext"));
    try testing.expect(isReturnsTwiceName("libc.vfork"));
    try testing.expect(!isReturnsTwiceName("longjmp"));
    try testing.expect(!isReturnsTwiceName("my_setjmp_wrapper"));
}

test "Wave I4: single-caller non-leaf cap preserves HashMap.getOrPut inlining while rejecting orchestrators" {
    const testing = std.testing;
    // Medium loop-free non-leaf single-caller helpers (e.g. `HashMap.getOrPutContextAdapted`
    // in `hashmap_churn`) MUST remain allowed up to 320 insts & 8 hot calls!
    try testing.expect(singleCallerSizeAndCallsAllowed(false, 220, 4));
    try testing.expect(singleCallerSizeAndCallsAllowed(false, 320, 8));
    // Giant or high-call-count non-leaf orchestrators MUST be rejected.
    try testing.expect(!singleCallerSizeAndCallsAllowed(false, 321, 1));
    try testing.expect(!singleCallerSizeAndCallsAllowed(false, 100, 9));
    // Effectively-leaf single-caller helpers up to 600 insts stay allowed.
    try testing.expect(singleCallerSizeAndCallsAllowed(true, 600, 0));
    try testing.expect(!singleCallerSizeAndCallsAllowed(true, 601, 0));
}

test "Wave I12: tinyGuardedLoopAllowed admits zero-frame guarded loops inside branches of leaf-fast-path callers" {
    const testing = std.testing;
    // Inside a branch of a caller with a leaf fast path (e.g. `if (!ctx.is_reset) callResetCallbacks(ctx)`):
    // zero stack frame, <= 1 hot call, <= 64 insts, internal non-PIC non-error -> MUST be admitted!
    try testing.expect(tinyGuardedLoopAllowed(.conditional, true, true, 0, 1, 45));
    // Unconditional top-level call (not in a branch) in a leaf-fast-path caller -> stays rejected!
    try testing.expect(!tinyGuardedLoopAllowed(.straight_line, true, true, 0, 1, 45));
    // Non-leaf-fast-path caller (unconditional or in branch) -> admitted!
    try testing.expect(tinyGuardedLoopAllowed(.straight_line, false, true, 0, 1, 45));
    // Guard rails: cold, non-zero stack frame, >1 hot call, >64 insts, or exported/PIC/error -> rejected!
    try testing.expect(!tinyGuardedLoopAllowed(.cold, true, true, 0, 1, 45));
    try testing.expect(!tinyGuardedLoopAllowed(.conditional, true, true, 8, 1, 45));
    try testing.expect(!tinyGuardedLoopAllowed(.conditional, true, true, 0, 2, 45));
    try testing.expect(!tinyGuardedLoopAllowed(.conditional, true, true, 0, 1, 65));
    try testing.expect(!tinyGuardedLoopAllowed(.conditional, true, false, 0, 1, 45));
}

test "Wave I13: singleCallerLoopSroaAllowed admits internal loop-free zero-frame in-loop local-ptr helpers" {
    const testing = std.testing;
    // Positive cases: in real loop, non-cold, single-caller, depth < 3, internal clean,
    // loop-free, no indirect calls, zero stack frame, passes &local ptr, within SROA caps.
    try testing.expect(singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, false, false, 0, true, 1006, 11));
    try testing.expect(singleCallerLoopSroaAllowed(.real, .conditional, true, MAX_SINGLE_CALLER_DEPTH - 1, true, false, false, 0, true, MAX_SINGLE_CALLER_LOOP_SROA_INSTS, MAX_SINGLE_CALLER_LOOP_SROA_CALLS));

    // Guard rails: every single precondition must reject when violated.
    try testing.expect(!singleCallerLoopSroaAllowed(.none, .straight_line, true, 0, true, false, false, 0, true, 1006, 11)); // not in real loop
    try testing.expect(!singleCallerLoopSroaAllowed(.synthetic, .straight_line, true, 0, true, false, false, 0, true, 1006, 11)); // synthetic loop_switch_br only
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .cold, true, 0, true, false, false, 0, true, 1006, 11)); // cold
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, false, 0, true, false, false, 0, true, 1006, 11)); // multi-caller
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, MAX_SINGLE_CALLER_DEPTH, true, false, false, 0, true, 1006, 11)); // sc_depth cap
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, false, false, false, 0, true, 1006, 11)); // exported/PIC/error/large-switch
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, true, false, 0, true, 1006, 11)); // has loop
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, false, true, 0, true, 1006, 11)); // indirect call
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, false, false, 8, true, 1006, 11)); // non-zero stack frame
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, false, false, 0, false, 1006, 11)); // no &local ptr arg
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, false, false, 0, true, MAX_SINGLE_CALLER_LOOP_SROA_INSTS + 1, 11)); // inst cap
    try testing.expect(!singleCallerLoopSroaAllowed(.real, .straight_line, true, 0, true, false, false, 0, true, 1006, MAX_SINGLE_CALLER_LOOP_SROA_CALLS + 1)); // call cap
}

test {
    std.testing.refAllDecls(inline_cost);
}
