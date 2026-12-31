# Zest for Visual Studio Code

Syntax highlighting, semantic token scopes, Core `.zest` snippets, CLI commands, and built-in Language Server (`zest lsp`) support for `.zest`, `.zig`, and `.zon` files in Open-Core Zest 0.4.

## Features

- **Syntax Highlighting & Semantic Tokens:** Shared TextMate grammar for `.zest` (`source.zest`) and `.zig`/`.zon` (`source.zig` wrapping `source.zest`) covering `interface`, `Self`, `std.zest.*` (including the Open-Core `std.zest.gpu` stub and `TargetKind`), Zig 0.17 / Zest 0.4 keywords and `@builtins`, doc comments, and semantic token scopes (`interface`, `owner`, `view`).
- **Built-in LSP (`zest lsp`):** Live diagnostics, hover, go-to-definition, references, rename, signature help, ownership inlay hints (`Owner`, `Linear`, `View` on `.zest` files), document symbols, formatting, and quick-fixes across `.zest`, `.zig`, and `.zon` — with a **Status Bar** indicator (`$(flame) Zest LSP`) showing live health and crash recovery.
- **Built-in Test Runner & Debugger (Testing Explorer & Gutter ▶ Play):** Go/Rust-style native VS Code Testing integration for `.zest` and `.zig` files with green **▶ Play** gutter icons (**Run Test** & **Debug Test**), hierarchical Testing sidebar discovery, per-test pass/fail checkmarks, duration, inline failure locations, cancellation, automatic `zest build test` fallback for `build.zig` module imports, and native debugging via CodeLLDB (`vadimcn.vscode-lldb`) or C/C++ (`ms-vscode.cpptools`).
- **Core `.zest` Snippets (available in `.zest` and `.zig`):** `interface`, `boxiface`, `rciface`, `ownedslice`, `box`, `slotmap`, `outslice`, `scope`, `simiotest`, `arena`, `uring`, `pprof`, `cell`, `allocbudget`, `test`, `fn`.
- **Command Palette Actions:**
  - **Zest: Check Current File / Workspace** (`zest.check`)
  - **Zest: Run Tests** (`zest.test`)
  - **Zest: Generate Docs (zest doc)** (`zest.doc`)
  - **Zest: Toggle Ownership Inlay Hints** (`zest.toggleInlayHints`, language-scoped to `[zest]`)
  - **Zest: Explain Diagnostic Code** (`zest.explainCode`)
  - **Zest: Restart Language Server** (`zest.restartLsp`)

## Package & Install (`.vsix`)

1. Ensure `zest` is on your `PATH` (or configure `"zest.path"` in VS Code Settings).
2. Build the `.vsix` package using the helper script (or `@vscode/vsce` directly):
   ```bash
   cd editors/vscode
   ./package_vsix.sh
   ```
   Or manually:
   ```bash
   cd editors/vscode
   npm install --omit=dev
   npx @vscode/vsce package
   ```
3. Install the generated package into VS Code:
   ```bash
   code --install-extension zest-lang-0.4.0.vsix
   ```

## Local Development & Testing

Run the extension validation and mocked-`vscode` unit tests (zero npm dependencies required):

```bash
cd editors/vscode
./package_vsix.sh --check-only
```

To debug in an Extension Development Host, run `npm install`, open `editors/vscode` in VS Code, and press **F5**.

## Settings

| Setting | Default | Description |
| --- | --- | --- |
| `zest.path` | `"zest"` | Path to the `zest` compiler binary |
| `zest.lsp.enable` | `true` | Enable the built-in `zest lsp` server |
| `zest.formatOnSave` | `false` | Format `.zest`, `.zig`, and `.zon` files automatically on save |
| `zest.debug.type` | `"auto"` | Debugger for **Debug Test** (`"auto"`, `"lldb"`, or `"cppdbg"`) |
