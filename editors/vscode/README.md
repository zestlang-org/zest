# Zest for Visual Studio Code

Syntax highlighting, semantic token scopes, Core `.zest` & GPU snippets, CLI commands, and built-in Language Server (`zest lsp`) support for Zest 0.4.

## Features

- **Syntax Highlighting & Semantic Tokens:** Full `.zest` grammar covering `interface`, `Self`, `std.zest.*` / `std.zest.gpu.*` types and intrinsics, Zig 0.17 / Zest 0.4 keywords and `@builtins`, doc comments, and semantic token scopes (`interface`, `owner`, `view`, `gpu`).
- **Built-in LSP (`zest lsp`):** Live diagnostics, hover, go-to-definition, references, rename, signature help, ownership inlay hints (`Owner`, `Linear`, `View`), document symbols, formatting, and quick-fixes — with a **Status Bar** indicator (`$(flame) Zest LSP`) showing live health and crash recovery.
- **Core `.zest` & GPU Snippets:** `interface`, `boxiface`, `rciface`, `ownedslice`, `box`, `slotmap`, `outslice`, `scope`, `simiotest`, `gpu_kernel`, `arena`, `uring`, `pprof`, `cell`, `allocbudget`, `test`, `fn`.
- **Command Palette Actions:**
  - **Zest: Check Current File / Workspace** (`zest.check`)
  - **Zest: Run Tests** (`zest.test`)
  - **Zest: Generate Docs (zest doc)** (`zest.doc`)
  - **Zest: Toggle Ownership Inlay Hints** (`zest.toggleInlayHints`)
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
| `zest.formatOnSave` | `false` | Format `.zest` files automatically on save |
