//! Fast standalone unit test driver for ZestSSA.
//!
//! Aggregates all thematic test suites under `tests/` together with the transitive
//! module unit tests (`stack_budget`, `func_cache`, `eval`, `export_lean`,
//! `accel_seam`) so `zest test src/zest_ssa/test.zig` runs the complete Open-Core suite.

const testing = @import("std").testing;

const stack_budget = @import("stack_budget.zig");
const func_cache = @import("func_cache.zig");
const eval_mod = @import("eval.zig");
const export_lean = @import("export_lean.zig");
const accel_seam = @import("accel_seam.zig");
const x86_evex = @import("arch/x86_64/evex.zig");

const core_ir_cfg_test = @import("tests/core_ir_cfg_test.zig");
const range_soundness_test = @import("tests/range_soundness_test.zig");
const regalloc_test = @import("tests/regalloc_test.zig");
const zest_opt_ssa_test = @import("tests/zest_opt_ssa_test.zig");
const aarch64_test = @import("tests/aarch64_test.zig");
const wide_int_phases_test = @import("tests/wide_int_phases_test.zig");
const x86_64_waves_test = @import("tests/x86_64_waves_test.zig");
const accuracy_torture_test = @import("tests/accuracy_torture_test.zig");
const unroll_jam_test = @import("tests/unroll_jam_test.zig");
const switch_cluster_opt_test = @import("tests/switch_cluster_opt_test.zig");

test {
    testing.refAllDecls(stack_budget);
    testing.refAllDecls(func_cache);
    testing.refAllDecls(eval_mod);
    testing.refAllDecls(export_lean);
    testing.refAllDecls(accel_seam);
    testing.refAllDecls(x86_evex);

    testing.refAllDecls(core_ir_cfg_test);
    testing.refAllDecls(range_soundness_test);
    testing.refAllDecls(regalloc_test);
    testing.refAllDecls(zest_opt_ssa_test);
    testing.refAllDecls(aarch64_test);
    testing.refAllDecls(wide_int_phases_test);
    testing.refAllDecls(x86_64_waves_test);
    testing.refAllDecls(accuracy_torture_test);
    testing.refAllDecls(unroll_jam_test);
    testing.refAllDecls(switch_cluster_opt_test);
}
