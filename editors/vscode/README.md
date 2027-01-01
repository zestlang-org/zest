# Zest for Visual Studio Code

Fast, safe code, fast. Official language support for `.zest`, `.zig`, and `.zon` files: syntax highlighting, snippets, semantic tokens, Test Explorer integration, and Zest's built-in Language Server (`zest lsp`) and Debugger (`zest dap`).

Requires the `zest` compiler binary (`v0.4.0` or later) on your `PATH`, or configured via `zest.path`. See [zestlang.org/install.html](https://zestlang.org/install.html) to install Zest.

## Features

- **Syntax Highlighting & Semantic Tokens:** TextMate grammars for `.zest`, `.zig`, and `.zon` covering `interface`, `Self`, `std.zest.*`, Zig 0.17 keywords and `@builtins`, doc comments, and semantic token scopes (`interface`, `owner`, `view`).
- **Built-in Language Server (`zest lsp`):** Live diagnostics, hover, go-to-definition, references, rename, signature help, ownership inlay hints (`Owner`, `Linear`, `View` on `.zest` files), document symbols, workspace symbols, formatting, and quick-fixes — with a status bar indicator (`$(flame) Zest LSP`) showing live health and automatic crash recovery.
- **Built-in Test Runner & Debugger (`zest dap`):** Native VS Code Testing sidebar discovery and green **▶ Play** gutter icons (**Run Test** and **Debug Test**) with per-test pass/fail status, timings, inline failure locations, cancellation, and `zest build test` support. Debugs directly with Zest's built-in `zest dap` debugger on Linux, macOS, and Windows (or optionally CodeLLDB / `cpptools`).
- **Snippets (`.zest` and `.zig`):** `interface`, `boxiface`, `rciface`, `ownedslice`, `box`, `slotmap`, `outslice`, `scope`, `simiotest`, `arena`, `uring`, `pprof`, `cell`, `allocbudget`, `test`, `fn`.
- **Command Palette Actions:**
  - **Zest: Check Current File / Workspace** (`zest.check`)
  - **Zest: Run Tests** (`zest.test`)
  - **Zest: Generate Docs (zest doc)** (`zest.doc`)
  - **Zest: Toggle Ownership Inlay Hints** (`zest.toggleInlayHints`, scoped to `[zest]`)
  - **Zest: Explain Diagnostic Code** (`zest.explainCode`)
  - **Zest: Restart Language Server** (`zest.restartLsp`)

## Settings

| Setting | Default | Description |
| --- | --- | --- |
| `zest.path` | `"zest"` | Path to the `zest` compiler binary |
| `zest.lsp.enable` | `true` | Enable the built-in `zest lsp` server |
| `zest.formatOnSave` | `false` | Format `.zest`, `.zig`, and `.zon` files automatically on save |
| `zest.debug.type` | `"auto"` | Debugger for **Debug Test** (`"auto"`, `"zest"`, `"lldb"`, or `"cppdbg"`) |

## Packaging & Local Development

Validate manifests, icon, syntax, and unit tests (zero npm dependencies required):

```bash
cd editors/vscode
./package_vsix.sh --check-only
```

Build a `.vsix` package locally:

```bash
cd editors/vscode
./package_vsix.sh
code --install-extension zest-lang-0.4.0.vsix
```

To debug in an Extension Development Host, run `npm install`, open `editors/vscode` in VS Code, and press **F5**.
