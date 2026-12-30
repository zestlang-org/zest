# Zest for Zed

Zed language extension for Zest 0.4 (`.zest`) files, providing Tree-sitter syntax highlighting (`languages/zest/highlights.scm`), the built-in `zest lsp` language server (`src/lib.rs` + `[language_servers.zest-lsp]`), and canonical formatting via `zest fmt --stdin`.

## Option 1: Install as a Zed Dev Extension (Recommended)

Zed registers custom language servers through WebAssembly extensions built with Rust (`zed_extension_api`), rather than standalone `settings.json` entries.

### Prerequisites
- `zest` on your `PATH` (or configured via `lsp.zest-lsp.binary.path` below)
- Rust toolchain with the `wasm32-wasip1` target (`rustup target add wasm32-wasip1`) so Zed can compile `editors/zed` when loading it as a dev extension

### Steps
1. In Zed, open the Command Palette and run **zed: install dev extension**, then select `editors/zed` from your Zest checkout.
2. Open any `.zest` file — Zed automatically detects the `Zest` language, loads `languages/zest/highlights.scm`, and starts `zest lsp`.
3. Optionally configure formatting on save, ownership inlay hints, or a custom `zest` binary path in your Zed `settings.json` (`Cmd+,` / `Ctrl+,`):

```json
{
  "lsp": {
    "zest-lsp": {
      "binary": {
        "path": "/path/to/zest",
        "arguments": ["lsp"]
      }
    }
  },
  "languages": {
    "Zest": {
      "format_on_save": "on",
      "formatter": {
        "external": {
          "command": "zest",
          "arguments": ["fmt", "--stdin"]
        }
      },
      "inlay_hints": {
        "enabled": true
      }
    }
  }
}
```

## Option 2: Zero-Build Fallback via `.zed/settings.json` (No Rust Toolchain Required)

If you already have Zed's built-in/official **Zig** extension installed and do not want to compile a dev extension, you can map `.zest` files to the `Zig` language and point its `zls` server binary at `zest lsp` in a **project-local** `.zed/settings.json`:

```json
{
  "file_types": {
    "Zig": ["zest"]
  },
  "lsp": {
    "zls": {
      "binary": {
        "path": "zest",
        "arguments": ["lsp"]
      }
    }
  },
  "languages": {
    "Zig": {
      "format_on_save": "on",
      "formatter": {
        "external": {
          "command": "zest",
          "arguments": ["fmt", "--stdin"]
        }
      },
      "inlay_hints": {
        "enabled": true
      }
    }
  }
}
```

> **Note:** Put this fallback in project-local `.zed/settings.json` (not your global `~/.config/zed/settings.json`), because overriding `lsp.zls.binary` replaces `zls` for any `Zig` buffers in that workspace.

## Capabilities

With `zest lsp` enabled, Zed provides:
- Live diagnostics and quick-fix code actions
- Completions (`interface`, `std.zest.*`, `std.zest.gpu.*`), hover, go-to-definition, references, rename, and signature help
- Core `.zest` ownership inlay hints (`Owner`, `Linear`, `View`) and semantic tokens (`interface`, `owner`, `view`, `gpu`)
- Canonical formatting on save via `zest fmt --stdin`
