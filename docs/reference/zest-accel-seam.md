# External Accelerator Plugin Seam (`zest-accel` / `ZACC` v1)

Public Zest ships a zero-LLVM CPU compiler (`x86_64` and `aarch64`) with zero proprietary GPU backend code linked into the `zest` binary. GPU and accelerator code generation (NVIDIA PTX, AMD AMDGCN, Apple Metal MSL, Vulkan SPIR-V, TPU) plugs in strictly across a versioned, process-isolated binary wire protocol spoken by an external `zest-accel` executable.

This separation keeps the open-core `zest` compiler small and auditable while allowing accelerator plugins to be distributed, customized, and updated independently without rebuilding `zest`.

---

## Architecture Overview

```text
  .zest / .zig kernel (callconv(.spirv_kernel))
         │
         ▼  Zest frontend -> AIR -> ZestSSA middle-end
            (lower_air -> verify -> mem2reg -> simplify_cfg -> gvn -> range -> licm)
         │
         ▼  src/zest_ssa/accel_seam.zig
            Encode canonical little-endian ZACC v1 request envelope
         │
         ├──► stdin pipe ──► zest-accel compile --abi=1
         │                         │
         │◄── stdout pipe ◄────────┘  ZACR v1 response envelope (status + artifact + diag)
         │
         ▼  link/Spirv.zig writes compiled artifact bytes verbatim to -femit-bin
```

---

## Plugin Discovery & Default Open-Core Stub Behavior

When an accelerator target is selected via `ZEST_ACCEL_TARGET` or `ZEST_SSA_{PTX,AMDGCN,MSL,SPIRV,TPU}=1`, `AccelSeam.resolveBinary` searches in order:

1. **`ZEST_ACCEL_BIN`** environment variable (if set and non-empty; explicit overrides never silently fall back to `PATH` when invalid or missing).
2. **Sibling binary** `zest-accel` (`zest-accel.exe` on Windows) next to the running `zest` executable.
3. **`PATH`** directory scan for `zest-accel` (`zest-accel.exe` on Windows).

When no `zest-accel` binary is installed (the default Open-Core installation):

- `AccelSeam.compileKernel` returns `error.AccelPluginNotInstalled` and emits:
  ```text
  GPU/accelerator compilation requires the 'zest-accel' plugin (not found). Set ZEST_ACCEL_BIN or install zest-accel.
  ```
- `std.zest.gpu` exposes a compile-time stub (`available = false`, `accel_abi_version = 1`, `Error = error{AccelPluginNotInstalled}`).
- Standard CPU builds (`x86_64`, `aarch64`) and upstream Zig `stage2_spirv` compilations (when no accelerator env var is set) are completely unaffected.

---

## Environment Variables

| Variable | Values | Effect |
|---|---|---|
| `ZEST_ACCEL_BIN` | File path | Explicit path to the `zest-accel` plugin executable. |
| `ZEST_ACCEL_TARGET` | `ptx`, `amdgcn`, `msl`, `spirv`, `tpu` | Selects the accelerator target routed to `zest-accel`. |
| `ZEST_ACCEL_ARCH` | Target string (e.g. `sm_89`, `gfx90c`) | Optional target architecture forwarded in the `ZACC` v1 header. |
| `ZEST_SSA_PTX`, `ZEST_SSA_AMDGCN`, `ZEST_SSA_MSL`, `ZEST_SSA_SPIRV`, `ZEST_SSA_TPU` | `1` | Single-target shorthand aliases for `ZEST_ACCEL_TARGET` (mutually exclusive). |

---

## Binary Wire Protocol (`ZACC` v1 / `ZACR` v1)

All multi-byte integers are encoded in canonical **little-endian** byte order with zero uninitialized padding. Decoders enforce strict upper bounds (`MAX_REQUEST_BYTES = 64 MiB`, `MAX_RESPONSE_BYTES = 64 MiB`, `MAX_DIAG_BYTES = 256 KiB`, `MAX_NAME_BYTES = 4096`) and reject malformed magic, unknown ABI versions, non-zero reserved bits, invalid enum discriminants, truncated inputs, and trailing bytes.

### Request Envelope (`ZACC` v1, written to plugin `stdin`)

```text
Fixed Header (32 bytes):
  [0..4]   magic:           [4]u8 = "ZACC"
  [4..6]   version:         u16   = 1
  [6]      target_kind:     u8    (0=ptx, 1=amdgcn, 2=msl, 3=spirv, 4=tpu)
  [7]      reserved:        u8    = 0
  [8..10]  flags:           u16   (bit0=trace_waves, bit1=fast_math, bit2=debug_info, bits3..15=0)
  [10..12] entry_name_len:  u16
  [12..14] target_arch_len: u16
  [14..16] header_pad:      u16   = 0
  [16..28] workgroup_size:  [3]u32 (x, y, z)
  [28..32] push_const_size: u32

Variable Header:
  entry_name:               [entry_name_len]u8
  target_arch:              [target_arch_len]u8

Flat-SoA ZestSSA Function Section:
  func_payload_len:         u32
  func_payload:             [func_payload_len]u8
    - Function metadata:    name, ptr_bits, endian, abi_cc, flags
    - Return types & slots: ret_types[], stack_slots[], gpu_shared_slots[]
    - Blocks (flat SoA):    param_counts[], inst_counts[], params_flat[], insts_flat[]
    - Constants pool:       const_pool: [const_count]u64
    - Extra pool:           extra: [extra_count]u32
    - Instructions (SoA):   ops[], tys[], blocks[], canonical per-op payloads
```

### Response Envelope (`ZACR` v1, read from plugin `stdout`)

```text
Fixed Header (16 bytes):
  [0..4]   magic:           [4]u8 = "ZACR"
  [4..6]   version:         u16   = 1
  [6]      status:          u8    (0=ok, 1=unsupported, 2=invalid_ir, 3=license_required, 4=internal_error)
  [7]      reserved:        u8    = 0
  [8..12]  artifact_len:    u32
  [12..16] diag_len:        u32

Payload:
  artifact_bytes:           [artifact_len]u8
  diag_msg:                 [diag_len]u8
```

### Process Contract

- `zest` invokes `<zest-accel> compile --abi=1` with `stdin`, `stdout`, and `stderr` piped.
- `zest` writes the complete `ZACC` v1 envelope to `stdin` and closes `stdin` so the plugin observes EOF.
- For `status == ok`, the plugin must exit with code `0`; `artifact_bytes` is returned verbatim to the linker.
- For non-`ok` statuses (`unsupported`, `invalid_ir`, `license_required`, `internal_error`), `diag_msg` is surfaced cleanly to the user. Non-zero exits without a valid `ZACR` frame surface `stderr`.

---

## Implementation & Tests

- Wire protocol, plugin discovery, and subprocess driver: [`src/zest_ssa/accel_seam.zig`](../../src/zest_ssa/accel_seam.zig)
- Unit tests (round-trips, malformed rejection, OOM sweep, stub behavior, mock plugin pipe tests): [`src/zest_ssa/accel_seam_test.zig`](../../src/zest_ssa/accel_seam_test.zig)
- Open-Core standard library stub: [`lib/std/zest/gpu.zig`](../../lib/std/zest/gpu.zig)
