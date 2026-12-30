//! Enum-first inlining cost model, C-ABI interposition policy, and single-pass
//! call-site decision logic for ZestOpt (`inline.zig`).
//!
//! Why this module exists:
//! - Replaces tangled boolean parameter tuples (`(in_loop, in_real_loop)`,
//!   `(in_branch, in_cold)`, `(caller_is_pic_or_dyn, allow_c_cc_inline)`, `hot_phase`)
//!   with crisp domain enums so impossible states (such as `in_loop == false` with
//!   `in_real_loop == true`) are unrepresentable at compile time.
//! - Keeps all Wave I13 tuned budgets, stack-frame caps, and tier predicates in one
//!   ZCU-free module so `decideInline` can be audited and unit-tested in milliseconds.

const std = @import("std");

// ============================================================================
// Tuned Inlining Budgets & Caps (Wave I13)
// ============================================================================

pub const MAX_TINY_INLINE_INSTS: usize = 32;
/// Slightly wider tiny cap for internal non-PIC guarded-loop helpers with at most one hot call
/// and zero stack frame (e.g. `MemoryContextCallResetCallbacks`: `while (cb != null) cb->func(cb->arg)`).
pub const MAX_TINY_GUARDED_LOOP_INSTS: usize = 64;
/// Caps on small non-exported loop callees inlined at comptime integer-constant argument sites
/// (`<= 96` general const-int; `<= 224` when ALSO passing a local `&alloc` stack pointer, e.g.
/// `internal_putbytes(&msgtype, 1)` / `internal_putbytes(&n32, 4)`), capped at `<= 3` per caller.
pub const MAX_SMALL_CONST_ARG_LOOP_INSTS: usize = 96;
pub const MAX_LOCAL_CONST_ARG_LOOP_INSTS: usize = 224;
pub const MAX_SMALL_CONST_ARG_LOOP_STACK_BYTES: u32 = 64;
pub const MAX_SMALL_CONST_ARG_LOOP_INLINES_PER_CALLER: u8 = 3;
pub const MAX_INLINE_INSTS: usize = 96;
/// Tight caps for non-leaf callees making >= 2 hot calls: inlining a multi-call
/// callee saves at most 1 call while duplicating >= 2 calls and raising register pressure.
pub const MAX_NONLEAF_MULTI_CALL_INSTS: usize = 48;
pub const MAX_NONLEAF_MULTI_CALL_LOOP_INSTS: usize = 64;
/// Strict const-arg specialization cap for non-leaf callees (`has_hot_call` / `has_indirect_call`):
/// prevents passing `0`/`null`/`false` from exploding multi-call functions while keeping full
/// `MAX_CONST_ARG_INLINE_INSTS` specialization for pure-leaf callees (e.g. `Wyhash.hash`).
pub const MAX_NONLEAF_CONST_ARG_INSTS: usize = 128;
pub const MAX_LOOP_ERR_INLINE_INSTS: usize = 128;
pub const MAX_LOOP_INLINE_INSTS: usize = 240;
pub const MAX_CONST_ARG_INLINE_INSTS: usize = 768;
pub const MAX_SAFE_CONST_ARG_HOT_INSTS: usize = 1280;
pub const MAX_SINGLE_CALLER_INSTS: usize = 600;
/// Single-caller override caps for non-leaf callees: allows medium single-caller
/// work loops (e.g. an executor loop) while refusing huge multi-call orchestrators.
pub const MAX_SINGLE_CALLER_NONLEAF_INSTS: usize = 320;
pub const MAX_SINGLE_CALLER_NONLEAF_CALLS: u16 = 8;
/// Single-caller in-loop SROA caps for internal, loop-free, zero-frame helpers passed a
/// caller `&local` pointer inside a real loop (e.g. a per-field record/tuple encoder
/// updating caller-owned cursor and bitmask pointers). Because the callee is non-exported
/// and has a single caller, inlining eliminates the out-of-line symbol (net code size <= 0)
/// while letting `mem2reg` promote address-taken locals into loop-carried registers.
pub const MAX_SINGLE_CALLER_LOOP_SROA_INSTS: usize = 1280;
pub const MAX_SINGLE_CALLER_LOOP_SROA_CALLS: u16 = 16;
pub const MAX_SINGLE_CALLER_DEPTH: usize = 3;

/// Aggregate callee stack-buffer byte caps (sum of `.alloc` and `.ret_ptr` pointee `abiSize`
/// for types strictly larger than `STACK_ALLOC_MIN_COUNT_BYTES`, skipping small scalar/slice
/// locals that `mem2reg` promotes to registers).
pub const STACK_ALLOC_MIN_COUNT_BYTES: u64 = 32;
pub const MAX_INLINE_STACK_FRAME_BYTES: u32 = 256;
pub const MAX_INLINE_STACK_FRAME_BYTES_UNCOND: u32 = 512;
pub const MAX_CUMULATIVE_INLINE_STACK_BYTES: u32 = 1536;
/// Maximum `InlineCache` lookups permitted per `cachedIsEffectivelyLeaf` DAG check,
/// matching `LeafMemo`'s 32-entry capacity.
pub const MAX_LEAF_CHECK_VISITS: u8 = 32;
/// Minimum case count for a `switch_br`/`loop_switch_br` to disqualify `is_tiny`/`is_trivial_leaf`.
pub const LARGE_SWITCH_CASES_THRESHOLD: u32 = 8;
/// Maximum non-inlined hot calls a caller may have and still qualify as a leaf fast-path wrapper.
pub const MAX_LEAF_FAST_PATH_NONLEAF_CALLS: u16 = 3;
pub const MAX_RAW_CONST_ARG_INSTS: usize = 2400;
/// Cap on buffered AIR memory held while accumulating a whole-TU snapshot.
pub const MAX_DEFERRED_AIR_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_INLINE_DEPTH: usize = 12;
pub const MAX_TINY_LEAF_EXTRA_DEPTH: usize = 4;
pub const MAX_INLINE_GROWTH: usize = 2560;
pub const MAX_TINY_GROWTH: usize = 1024;
pub const MAX_TRIVIAL_LEAF_INSTS: usize = 16;
pub const MAX_TRIVIAL_LEAF_INLINES: usize = 512;
pub const MAX_PREPARE_DEPTH: u32 = 14;

// ============================================================================
// Domain Enums (Illegal States Unrepresentable)
// ============================================================================

/// Effective ELF/COFF symbol linkage recorded for exported `Nav`s in `InlineCache.exported_navs`.
/// When a `Nav` is exported multiple times, `.weak` dominates `.strong` because any weak alias
/// permits external link/load-time override and must unconditionally block inlining.
pub const ExportLinkage = enum(u8) {
    strong,
    weak,
};

/// Enclosing loop nesting classification at a call site.
///
/// Replaces the `(in_loop: bool, in_real_loop: bool)` pair so the impossible state
/// `(in_loop = false, in_real_loop = true)` cannot be represented.
pub const LoopContext = enum {
    /// Outside any `.loop` or `.loop_switch_br`.
    none,
    /// Inside a 2-state `.loop_switch_br` with no `else` arm (typically an acyclic
    /// goto-cleanup state machine like `s0 -> s1`), not enclosed in a real loop.
    synthetic,
    /// Inside a genuine `.loop` or multi-state (`> 2` cases or non-empty `else`) `.loop_switch_br`.
    real,

    pub inline fn inAnyLoop(self: LoopContext) bool {
        return self != .none;
    }

    pub inline fn inRealLoop(self: LoopContext) bool {
        return self == .real;
    }

    /// Transitions `self` when entering an inner loop of kind `inner` (monotone:
    /// `.none < .synthetic < .real`).
    pub inline fn enter(self: LoopContext, inner: LoopContext) LoopContext {
        if (self == .real or inner == .real) return .real;
        if (self == .synthetic or inner == .synthetic) return .synthetic;
        return .none;
    }
};

/// Control-flow heat and branch nesting at a call site.
///
/// Replaces `(in_branch: bool, in_cold: bool)` — every cold site (`cond_br` cold arm,
/// `switch_br` cold arm, `try` else body) is implicitly inside a branch.
pub const SiteHeat = enum {
    /// Unconditional top-level / linear path (never entered a branch or cold arm).
    straight_line,
    /// Inside a non-cold conditional/switch branch arm.
    conditional,
    /// Inside a cold, unlikely, error (`try`/`is_err`), or diverging (`trap`/`unreach`/`noreturn`) arm.
    cold,

    pub inline fn isCold(self: SiteHeat) bool {
        return self == .cold;
    }

    pub inline fn isStraightLine(self: SiteHeat) bool {
        return self == .straight_line;
    }

    pub inline fn isConditional(self: SiteHeat) bool {
        return self == .conditional;
    }

    /// Transitions `self` upon entering a branch arm whose coldness is `arm_is_cold`.
    pub inline fn enterBranchArm(self: SiteHeat, arm_is_cold: bool) SiteHeat {
        if (self == .cold or arm_is_cold) return .cold;
        return .conditional;
    }
};

/// Two-phase hot-before-cold inlining pass phase (`hot_first` -> `remaining`).
pub const InlinePhase = enum {
    /// Phase 1: prioritize in-loop calls and tiny/tiny-guarded-loop callees.
    hot_first,
    /// Phase 2: inline remaining non-loop call sites with leftover budget.
    remaining,
};

/// C-ABI cross-function inlining & symbol-interposition policy for a caller.
///
/// Replaces `(caller_is_pic_or_dyn: bool, allow_c_cc_inline: bool)` previously threaded
/// across 6 functions, making interposition soundness a single explicit check (`allowsCallee`).
pub const CAbiPolicy = enum {
    /// C-ABI inlining disabled (incremental build or partial TU flush where late
    /// `comptime { @export(...); }` statements may not yet be visible).
    disabled,
    /// Caller is compiled with PIC / `--rdynamic` / dynamic library: only non-exported
    /// C-ABI callees may be inlined; all exported (strong or weak) C-ABI callees stay out-of-line.
    non_interposable,
    /// Complete static non-PIC compilation unit: non-exported C-ABI callees and non-PIC
    /// strong exports may be inlined; weak exports always remain out-of-line.
    static_all,

    pub inline fn init(allow_c_cc_inline: bool, caller_is_pic_or_dyn: bool) CAbiPolicy {
        if (!allow_c_cc_inline) return .disabled;
        return if (caller_is_pic_or_dyn) .non_interposable else .static_all;
    }

    /// Returns true iff `self` permits inlining a callee with the given C-ABI metadata.
    pub fn allowsCallee(
        self: CAbiPolicy,
        callee_is_c_cc: bool,
        callee_is_pic_or_dyn: bool,
        export_linkage: ?ExportLinkage,
    ) bool {
        if (!callee_is_c_cc) return true;
        return switch (self) {
            .disabled => false,
            .non_interposable => export_linkage == null,
            .static_all => if (export_linkage) |linkage|
                linkage != .weak and !callee_is_pic_or_dyn
            else
                true,
        };
    }
};

/// Classification returned by `decideInline` describing why a call site is accepted or skipped.
pub const InlineDecision = enum {
    skip,
    trivial_leaf,
    tiny,
    tiny_guarded_loop,
    small_const_arg_loop,
    single_caller_loop_sroa,
    single_caller,
    const_spec,
    standard,
};

/// Single-pass summary of call-site argument properties scanned once over `arg_param_indices`.
pub const ArgFeatures = struct {
    has_const_int: bool = false,
    has_const_scalar_or_slice_len: bool = false,
    has_any_interned: bool = false,
    has_local_alloc_ptr: bool = false,
};

/// Cheap pre-filter inputs available immediately from `InlineLookup` + caller context
/// without running `cachedIsEffectivelyLeaf`, `scanArgFeatures`, or `callsAllocOrIndirect`.
pub const SitePreCheck = struct {
    depth: usize,
    loop_ctx: LoopContext,
    site_heat: SiteHeat,
    phase: InlinePhase,
    caller_has_leaf_fast_path: bool,
    caller_calls_returns_twice: bool,
    remaining_stack_bytes: u32,
    is_single_caller: bool,
    export_linkage: ?ExportLinkage,
    callee_is_pic_or_dyn: bool,
    callee_is_error_union_ret: bool,
    callee_has_large_switch: bool,
    callee_has_loop: bool,
    callee_has_any_call: bool,
    callee_stack_frame_bytes: u32,
    callee_hot_call_count: u16,
    callee_non_dbg_len: usize,
    callee_arg_param_count: usize,
};

/// Result of `classifySitePreCheck`, capturing the cheap tier flags and whether the
/// call site survives cheap pre-filtering.
pub const PreCheckFlags = struct {
    pass: bool,
    is_tiny: bool,
    is_internal_clean: bool,
    is_tiny_guarded_loop: bool,
    is_trivial_leaf: bool,
};

/// Complete feature snapshot for a candidate call site evaluated by `decideInline`.
pub const CallSiteFeatures = struct {
    // Caller & traversal context
    depth: usize,
    sc_depth: usize,
    loop_ctx: LoopContext,
    site_heat: SiteHeat,
    phase: InlinePhase,
    caller_has_leaf_fast_path: bool,
    caller_calls_returns_twice: bool,
    remaining_budget: usize,
    remaining_tiny_budget: usize,
    remaining_trivial_inlines: usize,
    remaining_stack_bytes: u32,
    const_arg_loop_inlines: u8,

    // Callee metadata & linkage
    c_abi_policy: CAbiPolicy,
    callee_is_c_cc: bool,
    callee_is_pic_or_dyn: bool,
    export_linkage: ?ExportLinkage,
    is_single_caller: bool,
    non_dbg_len: usize,
    hot_non_dbg_len: usize,
    arg_param_count: usize,
    stack_frame_bytes: u32,
    hot_call_count: u16,
    has_loop: bool,
    has_any_call: bool,
    has_hot_call: bool,
    has_indirect_call: bool,
    has_large_switch: bool,
    is_error_union_ret: bool,

    // Call-site analyses (computed once after cheap pre-checks pass)
    is_effectively_leaf: bool,
    calls_alloc_or_indirect_hop1: bool,
    calls_alloc_or_indirect_hop2: bool,
    args: ArgFeatures,
};

/// Decision plus exact budget/override bookkeeping produced by `decideInline`.
pub const InlineOutcome = struct {
    decision: InlineDecision,
    budget_cost: usize = 0,
    used_single_caller_override: bool = false,
    count_small_const_arg_loop: bool = false,
};

// ============================================================================
// Pure Decision Predicates & Unified Cost Model
// ============================================================================

/// Returns true iff a single-caller callee satisfies the tiered size & hot-call caps.
///
/// Why: Effectively-leaf callees inline up to `MAX_SINGLE_CALLER_INSTS` (600), and
/// loop-free non-leaf single-caller helpers (including hot data-structure wrappers such as
/// `HashMap.getOrPutContextAdapted` called inside a benchmark/work loop) inline up to
/// `MAX_SINGLE_CALLER_NONLEAF_INSTS` (320) insts and `MAX_SINGLE_CALLER_NONLEAF_CALLS` (8)
/// hot calls while giant multi-call orchestrators remain out-of-line.
pub fn singleCallerSizeAndCallsAllowed(
    is_effectively_leaf: bool,
    non_dbg_len: usize,
    hot_call_count: u16,
) bool {
    if (is_effectively_leaf) return non_dbg_len <= MAX_SINGLE_CALLER_INSTS;
    return non_dbg_len <= MAX_SINGLE_CALLER_NONLEAF_INSTS and
        hot_call_count <= MAX_SINGLE_CALLER_NONLEAF_CALLS;
}

/// Returns true iff an in-loop call to a single-caller, internal, loop-free, zero-frame
/// helper taking a caller `&local` pointer qualifies for zero-bloat loop-SROA inlining.
///
/// Why: Loop callers whose only zero-call path to return is a 0-iteration loop exit
/// (`i >= n -> ret`) are flagged by `callerHasLeafFastPath`, which would otherwise keep a
/// single-caller per-iteration helper out-of-line and force caller locals (`&cursor`,
/// `&bitmask`) onto the stack across every iteration. Requiring `loop_ctx == .real` keeps
/// true leaf fast-path wrappers (whose slow-path calls live outside loops) untouched, while
/// `is_single_caller` + internal linkage guarantees net code size <= 0.
pub fn singleCallerLoopSroaAllowed(
    loop_ctx: LoopContext,
    site_heat: SiteHeat,
    is_single_caller: bool,
    sc_depth: usize,
    is_internal_clean: bool,
    has_loop: bool,
    has_indirect_call: bool,
    stack_frame_bytes: u32,
    has_local_alloc_ptr_arg: bool,
    non_dbg_len: usize,
    hot_call_count: u16,
) bool {
    return loop_ctx.inRealLoop() and
        !site_heat.isCold() and
        is_single_caller and
        sc_depth < MAX_SINGLE_CALLER_DEPTH and
        is_internal_clean and
        !has_loop and
        !has_indirect_call and
        stack_frame_bytes == 0 and
        has_local_alloc_ptr_arg and
        non_dbg_len <= MAX_SINGLE_CALLER_LOOP_SROA_INSTS and
        hot_call_count <= MAX_SINGLE_CALLER_LOOP_SROA_CALLS;
}

/// Returns true iff a tiny internal guarded-loop helper (e.g. a nullable callback list
/// `while (cb != null) cb->func(cb->arg)`) is eligible for inlining.
///
/// Why: Such helpers execute a 1-load null check on the common fast path and only loop/call
/// when non-null. Admitting them inside conditional branches of callers that have a leaf fast
/// path (`site_heat == .conditional and stack_frame_bytes == 0`) eliminates direct call
/// overhead while keeping zero stack frame growth so backend shrink-wrapping preserves the
/// caller's push-free fast path.
pub fn tinyGuardedLoopAllowed(
    site_heat: SiteHeat,
    caller_has_leaf_fast_path: bool,
    is_internal_clean: bool,
    stack_frame_bytes: u32,
    hot_call_count: u16,
    non_dbg_len: usize,
) bool {
    return !site_heat.isCold() and
        (!caller_has_leaf_fast_path or (site_heat.isConditional() and stack_frame_bytes == 0)) and
        is_internal_clean and
        stack_frame_bytes == 0 and
        hot_call_count <= 1 and
        non_dbg_len <= MAX_TINY_GUARDED_LOOP_INSTS;
}

/// Evaluates cheap stack-frame, `returns_twice`, depth, phase, and cold-site pre-filters
/// before any expensive DAG/arg inspection runs.
pub fn classifySitePreCheck(p: SitePreCheck) PreCheckFlags {
    const is_tiny = p.callee_non_dbg_len <= MAX_TINY_INLINE_INSTS and !p.callee_has_large_switch;
    const is_internal_clean = p.export_linkage == null and
        !p.callee_is_pic_or_dyn and
        !p.callee_is_error_union_ret and
        !p.callee_has_large_switch;
    const is_tiny_guarded_loop = tinyGuardedLoopAllowed(
        p.site_heat,
        p.caller_has_leaf_fast_path,
        is_internal_clean,
        p.callee_stack_frame_bytes,
        p.callee_hot_call_count,
        p.callee_non_dbg_len,
    );
    const is_trivial_leaf = !p.callee_has_loop and
        !p.callee_has_any_call and
        !p.callee_has_large_switch and
        p.callee_non_dbg_len <= MAX_TRIVIAL_LEAF_INSTS;

    const max_stack_bytes: u32 = if (!p.loop_ctx.inAnyLoop() and p.site_heat.isStraightLine() and !p.caller_has_leaf_fast_path and p.is_single_caller)
        MAX_INLINE_STACK_FRAME_BYTES_UNCOND
    else
        MAX_INLINE_STACK_FRAME_BYTES;

    var pass = true;
    if (p.callee_stack_frame_bytes > @min(max_stack_bytes, p.remaining_stack_bytes)) pass = false;
    if (p.caller_calls_returns_twice) {
        if (!is_trivial_leaf or p.callee_arg_param_count != 0 or
            p.callee_stack_frame_bytes != 0 or p.callee_non_dbg_len > 8) pass = false;
    }
    if (p.depth >= MAX_INLINE_DEPTH and !is_trivial_leaf) pass = false;
    if (p.phase == .hot_first and !p.loop_ctx.inAnyLoop() and !is_tiny and !is_tiny_guarded_loop) pass = false;
    if (p.site_heat.isCold() and !is_tiny) pass = false;

    return .{
        .pass = pass,
        .is_tiny = is_tiny,
        .is_internal_clean = is_internal_clean,
        .is_tiny_guarded_loop = is_tiny_guarded_loop,
        .is_trivial_leaf = is_trivial_leaf,
    };
}

/// Pure, self-contained Wave I13 inlining cost model evaluating `CallSiteFeatures` into
/// an `InlineOutcome` (`InlineDecision` + exact budget/override bookkeeping).
pub fn decideInline(f: CallSiteFeatures) InlineOutcome {
    if (f.depth >= MAX_INLINE_DEPTH + MAX_TINY_LEAF_EXTRA_DEPTH) return .{ .decision = .skip };
    if (!f.c_abi_policy.allowsCallee(f.callee_is_c_cc, f.callee_is_pic_or_dyn, f.export_linkage)) {
        return .{ .decision = .skip };
    }

    const pre = classifySitePreCheck(.{
        .depth = f.depth,
        .loop_ctx = f.loop_ctx,
        .site_heat = f.site_heat,
        .phase = f.phase,
        .caller_has_leaf_fast_path = f.caller_has_leaf_fast_path,
        .caller_calls_returns_twice = f.caller_calls_returns_twice,
        .remaining_stack_bytes = f.remaining_stack_bytes,
        .is_single_caller = f.is_single_caller,
        .export_linkage = f.export_linkage,
        .callee_is_pic_or_dyn = f.callee_is_pic_or_dyn,
        .callee_is_error_union_ret = f.is_error_union_ret,
        .callee_has_large_switch = f.has_large_switch,
        .callee_has_loop = f.has_loop,
        .callee_has_any_call = f.has_any_call,
        .callee_stack_frame_bytes = f.stack_frame_bytes,
        .callee_hot_call_count = f.hot_call_count,
        .callee_non_dbg_len = f.non_dbg_len,
        .callee_arg_param_count = f.arg_param_count,
    });
    if (!pre.pass) return .{ .decision = .skip };

    const is_tiny = pre.is_tiny;
    const is_internal_clean = pre.is_internal_clean;
    const is_tiny_guarded_loop = pre.is_tiny_guarded_loop;
    const is_trivial_leaf = pre.is_trivial_leaf;
    const is_pure_leaf = !f.has_hot_call and !f.has_indirect_call;
    const in_loop = f.loop_ctx.inAnyLoop();

    // Small static loop callee passing a comptime integer constant, capped at <= 3 per caller.
    const is_small_const_arg_loop = !f.site_heat.isCold() and
        f.const_arg_loop_inlines < MAX_SMALL_CONST_ARG_LOOP_INLINES_PER_CALLER and
        f.export_linkage == null and
        !f.callee_is_pic_or_dyn and
        !f.is_error_union_ret and
        !f.has_large_switch and
        !f.has_indirect_call and
        f.has_loop and
        f.stack_frame_bytes <= MAX_SMALL_CONST_ARG_LOOP_STACK_BYTES and
        f.args.has_const_int and
        ((f.args.has_local_alloc_ptr and f.non_dbg_len <= MAX_LOCAL_CONST_ARG_LOOP_INSTS) or
            (!f.loop_ctx.inRealLoop() and !f.caller_has_leaf_fast_path and f.non_dbg_len <= MAX_SMALL_CONST_ARG_LOOP_INSTS));

    const is_single_caller_loop_sroa = singleCallerLoopSroaAllowed(
        f.loop_ctx,
        f.site_heat,
        f.is_single_caller,
        f.sc_depth,
        is_internal_clean,
        f.has_loop,
        f.has_indirect_call,
        f.stack_frame_bytes,
        f.args.has_local_alloc_ptr,
        f.non_dbg_len,
        f.hot_call_count,
    );

    if (f.caller_has_leaf_fast_path and
        !f.is_effectively_leaf and
        !is_tiny and
        !is_tiny_guarded_loop and
        !is_small_const_arg_loop and
        !is_single_caller_loop_sroa)
    {
        return .{ .decision = .skip };
    }

    const can_single_caller_override = f.is_single_caller and !f.site_heat.isCold() and
        f.sc_depth < MAX_SINGLE_CALLER_DEPTH and
        (singleCallerSizeAndCallsAllowed(f.is_effectively_leaf, f.non_dbg_len, f.hot_call_count) or is_single_caller_loop_sroa) and
        !(in_loop and f.has_loop) and
        (!f.is_error_union_ret or (!f.has_loop and !f.calls_alloc_or_indirect_hop2));

    var used_single_caller_override = false;
    if (!is_tiny and !is_tiny_guarded_loop and !is_small_const_arg_loop and f.calls_alloc_or_indirect_hop1) {
        if (f.is_error_union_ret) return .{ .decision = .skip };
        if (in_loop) {
            if (!can_single_caller_override) return .{ .decision = .skip };
            used_single_caller_override = true;
        }
    }

    if (f.is_error_union_ret and !is_tiny) {
        const err_rejected = if (is_pure_leaf) b: {
            const leaf_err_limit: usize = if (in_loop) 256 else 448;
            break :b f.hot_non_dbg_len > leaf_err_limit or f.non_dbg_len > 800;
        } else b: {
            const err_limit: usize = if (in_loop) MAX_LOOP_ERR_INLINE_INSTS else MAX_INLINE_INSTS;
            break :b f.has_loop or f.non_dbg_len > err_limit or f.calls_alloc_or_indirect_hop2;
        };
        if (err_rejected) {
            if (!can_single_caller_override) return .{ .decision = .skip };
            used_single_caller_override = true;
        }
    }

    const base_limit: usize = if (f.is_effectively_leaf)
        (if (in_loop)
            (if (f.is_error_union_ret)
                (if (is_pure_leaf) @as(usize, 256) else MAX_LOOP_ERR_INLINE_INSTS)
            else
                MAX_LOOP_INLINE_INSTS)
        else
            (if (f.is_error_union_ret)
                (if (is_pure_leaf) @as(usize, 448) else MAX_INLINE_INSTS)
            else
                @as(usize, 160)))
    else if (f.hot_call_count >= 2)
        (if (in_loop) MAX_NONLEAF_MULTI_CALL_LOOP_INSTS else MAX_NONLEAF_MULTI_CALL_INSTS)
    else
        (if (in_loop) MAX_LOOP_ERR_INLINE_INSTS else MAX_INLINE_INSTS);

    const eff_len: usize = if (is_pure_leaf and f.is_error_union_ret and f.non_dbg_len <= 800)
        f.hot_non_dbg_len
    else
        f.non_dbg_len;
    const is_const_spec = eff_len > base_limit;
    var admitted_by_const_spec = false;
    if (is_const_spec) {
        var allow_const_spec = false;
        if (f.is_effectively_leaf) {
            allow_const_spec = f.args.has_const_scalar_or_slice_len and
                (f.non_dbg_len <= MAX_CONST_ARG_INLINE_INSTS or
                    (!f.is_error_union_ret and f.hot_non_dbg_len <= MAX_SAFE_CONST_ARG_HOT_INSTS));
            if (!allow_const_spec and f.non_dbg_len <= MAX_CONST_ARG_INLINE_INSTS) {
                if ((f.non_dbg_len <= MAX_LOOP_INLINE_INSTS and f.args.has_any_interned) or
                    (!f.is_error_union_ret and f.args.has_local_alloc_ptr))
                {
                    allow_const_spec = true;
                }
            }
        } else {
            allow_const_spec = is_small_const_arg_loop or
                (f.args.has_const_scalar_or_slice_len and
                    !f.has_loop and
                    f.hot_call_count <= 2 and
                    f.non_dbg_len <= MAX_NONLEAF_CONST_ARG_INSTS);
        }
        if (allow_const_spec) {
            admitted_by_const_spec = true;
        } else if (can_single_caller_override) {
            used_single_caller_override = true;
        } else {
            return .{ .decision = .skip };
        }
    }

    const budget_cost: usize = if (is_trivial_leaf)
        0
    else if (f.is_effectively_leaf and f.args.has_const_scalar_or_slice_len and (!used_single_caller_override or admitted_by_const_spec))
        @min(f.non_dbg_len, 48)
    else if (used_single_caller_override)
        @min(f.non_dbg_len, 512)
    else if (f.is_effectively_leaf and is_const_spec)
        @min(f.non_dbg_len, 192)
    else
        f.non_dbg_len;

    if (is_trivial_leaf) {
        if (f.remaining_trivial_inlines == 0) return .{ .decision = .skip };
    } else if (is_tiny or is_tiny_guarded_loop) {
        if (budget_cost > f.remaining_budget and f.non_dbg_len > f.remaining_tiny_budget) {
            return .{ .decision = .skip };
        }
    } else {
        if (budget_cost > f.remaining_budget) return .{ .decision = .skip };
    }

    const decision: InlineDecision = if (is_trivial_leaf)
        .trivial_leaf
    else if (is_tiny)
        .tiny
    else if (is_tiny_guarded_loop)
        .tiny_guarded_loop
    else if (is_small_const_arg_loop and admitted_by_const_spec)
        .small_const_arg_loop
    else if (used_single_caller_override and is_single_caller_loop_sroa)
        .single_caller_loop_sroa
    else if (used_single_caller_override)
        .single_caller
    else if (admitted_by_const_spec)
        .const_spec
    else
        .standard;

    return .{
        .decision = decision,
        .budget_cost = budget_cost,
        .used_single_caller_override = used_single_caller_override,
        .count_small_const_arg_loop = is_small_const_arg_loop and admitted_by_const_spec,
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

test "inline_cost: CAbiPolicy interposition rules" {
    const testing = std.testing;
    // Non-C-ABI callees are always permitted regardless of CAbiPolicy.
    try testing.expect(CAbiPolicy.disabled.allowsCallee(false, true, .weak));
    try testing.expect(CAbiPolicy.non_interposable.allowsCallee(false, true, .strong));
    // Disabled policy rejects every C-ABI callee.
    try testing.expect(!CAbiPolicy.disabled.allowsCallee(true, false, null));
    // Non-interposable (PIC/rdynamic/shared) permits only non-exported C-ABI callees.
    try testing.expect(CAbiPolicy.non_interposable.allowsCallee(true, false, null));
    try testing.expect(!CAbiPolicy.non_interposable.allowsCallee(true, false, .strong));
    try testing.expect(!CAbiPolicy.non_interposable.allowsCallee(true, false, .weak));
    // Static non-PIC permits non-exported and non-PIC strong exports, never weak or PIC strong exports.
    try testing.expect(CAbiPolicy.static_all.allowsCallee(true, false, null));
    try testing.expect(CAbiPolicy.static_all.allowsCallee(true, false, .strong));
    try testing.expect(!CAbiPolicy.static_all.allowsCallee(true, true, .strong));
    try testing.expect(!CAbiPolicy.static_all.allowsCallee(true, false, .weak));
}

test "inline_cost: LoopContext and SiteHeat transitions" {
    const testing = std.testing;
    try testing.expect(!LoopContext.none.inAnyLoop());
    try testing.expect(LoopContext.synthetic.inAnyLoop());
    try testing.expect(!LoopContext.synthetic.inRealLoop());
    try testing.expect(LoopContext.real.inRealLoop());
    try testing.expectEqual(LoopContext.synthetic, LoopContext.none.enter(.synthetic));
    try testing.expectEqual(LoopContext.real, LoopContext.synthetic.enter(.real));
    try testing.expectEqual(LoopContext.real, LoopContext.real.enter(.synthetic));

    try testing.expectEqual(SiteHeat.conditional, SiteHeat.straight_line.enterBranchArm(false));
    try testing.expectEqual(SiteHeat.cold, SiteHeat.straight_line.enterBranchArm(true));
    try testing.expectEqual(SiteHeat.cold, SiteHeat.cold.enterBranchArm(false));
}

test "inline_cost: decideInline covers all Wave I13 decision tiers" {
    const testing = std.testing;
    const base: CallSiteFeatures = .{
        .depth = 0,
        .sc_depth = 0,
        .loop_ctx = .none,
        .site_heat = .straight_line,
        .phase = .remaining,
        .caller_has_leaf_fast_path = false,
        .caller_calls_returns_twice = false,
        .remaining_budget = MAX_INLINE_GROWTH,
        .remaining_tiny_budget = MAX_TINY_GROWTH,
        .remaining_trivial_inlines = MAX_TRIVIAL_LEAF_INLINES,
        .remaining_stack_bytes = MAX_CUMULATIVE_INLINE_STACK_BYTES,
        .const_arg_loop_inlines = 0,
        .c_abi_policy = .static_all,
        .callee_is_c_cc = false,
        .callee_is_pic_or_dyn = false,
        .export_linkage = null,
        .is_single_caller = false,
        .non_dbg_len = 80,
        .hot_non_dbg_len = 80,
        .arg_param_count = 1,
        .stack_frame_bytes = 0,
        .hot_call_count = 0,
        .has_loop = false,
        .has_any_call = false,
        .has_hot_call = false,
        .has_indirect_call = false,
        .has_large_switch = false,
        .is_error_union_ret = false,
        .is_effectively_leaf = true,
        .calls_alloc_or_indirect_hop1 = false,
        .calls_alloc_or_indirect_hop2 = false,
        .args = .{},
    };

    // 1. Trivial leaf: 0 budget cost, admitted even in hot_first outside loops.
    {
        var f = base;
        f.phase = .hot_first;
        f.non_dbg_len = 12;
        f.hot_non_dbg_len = 12;
        const out = decideInline(f);
        try testing.expectEqual(InlineDecision.trivial_leaf, out.decision);
        try testing.expectEqual(@as(usize, 0), out.budget_cost);
    }

    // 2. Tiny guarded loop inside conditional branch of leaf-fast-path caller.
    {
        var f = base;
        f.phase = .hot_first;
        f.site_heat = .conditional;
        f.caller_has_leaf_fast_path = true;
        f.non_dbg_len = 48;
        f.hot_non_dbg_len = 48;
        f.has_loop = true;
        f.has_any_call = true;
        f.has_hot_call = true;
        f.hot_call_count = 1;
        f.is_effectively_leaf = false;
        const out = decideInline(f);
        try testing.expectEqual(InlineDecision.tiny_guarded_loop, out.decision);
    }

    // 3. Small const-int + local-alloc-ptr loop helper (e.g. internal_putbytes(&n32, 4)).
    {
        var f = base;
        f.loop_ctx = .synthetic;
        f.non_dbg_len = 180;
        f.hot_non_dbg_len = 180;
        f.has_loop = true;
        f.has_any_call = true;
        f.has_hot_call = true;
        f.hot_call_count = 1;
        f.is_effectively_leaf = false;
        f.args = .{ .has_const_int = true, .has_const_scalar_or_slice_len = true, .has_any_interned = true, .has_local_alloc_ptr = true };
        const out = decideInline(f);
        try testing.expectEqual(InlineDecision.small_const_arg_loop, out.decision);
        try testing.expect(out.count_small_const_arg_loop);
    }

    // 4. Single-caller in-loop SROA helper (Wave I13).
    {
        var f = base;
        f.phase = .hot_first;
        f.loop_ctx = .real;
        f.caller_has_leaf_fast_path = true;
        f.is_single_caller = true;
        f.non_dbg_len = 1006;
        f.hot_non_dbg_len = 1006;
        f.has_any_call = true;
        f.has_hot_call = true;
        f.hot_call_count = 11;
        f.is_effectively_leaf = false;
        f.args = .{ .has_local_alloc_ptr = true };
        const out = decideInline(f);
        try testing.expectEqual(InlineDecision.single_caller_loop_sroa, out.decision);
        try testing.expect(out.used_single_caller_override);
        try testing.expectEqual(@as(usize, 512), out.budget_cost);
    }

    // 5. Effectively-leaf const-arg specialization (discounted cost = 48).
    {
        var f = base;
        f.non_dbg_len = 400;
        f.hot_non_dbg_len = 400;
        f.args = .{ .has_const_scalar_or_slice_len = true };
        const out = decideInline(f);
        try testing.expectEqual(InlineDecision.const_spec, out.decision);
        try testing.expectEqual(@as(usize, 48), out.budget_cost);
    }

    // 6. Standard straight-line non-loop call skipped in hot_first, admitted in remaining.
    {
        var f = base;
        f.phase = .hot_first;
        try testing.expectEqual(InlineDecision.skip, decideInline(f).decision);
        f.phase = .remaining;
        try testing.expectEqual(InlineDecision.standard, decideInline(f).decision);
    }
}
