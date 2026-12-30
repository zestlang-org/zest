# Zest for Neovim

Zero-dependency Neovim plugin for Zest 0.4 (`.zest`) files:

- Automatic `filetype=zest` detection and instant Tree-sitter highlighting via the `zig` parser
- Native Neovim 0.11+ `vim.lsp.config("zest", ...)` + `vim.lsp.enable("zest")` (with `nvim-lspconfig` and `vim.lsp.start` fallbacks) for diagnostics, `interface` & `std.zest` / `std.zest.gpu` completions, references, rename, signature help, semantic tokens, hover, and formatting
- Automatic ownership inlay hints via `vim.lsp.inlay_hint.enable` on `LspAttach` (toggleable per-buffer or globally with `:ZestInlayHints[!]`)
- Commands: `:ZestCheck`, `:ZestTest`, `:ZestDoc`, `:ZestExplain`, `:ZestFmt`, `:ZestLspRestart`, `:ZestInlayHints`
- Optional format-on-save

## Installation

### `lazy.nvim`

```lua
{
  dir = "/path/to/zest/editors/nvim",
  name = "zest.nvim",
  ft = { "zest" },
  cmd = {
    "ZestCheck",
    "ZestTest",
    "ZestDoc",
    "ZestExplain",
    "ZestFmt",
    "ZestLspRestart",
    "ZestInlayHints",
  },
  opts = {
    zest_path = "zest",
    lsp = {
      enable = true,
      inlay_hints = true,
    },
    format_on_save = true,
  },
}
```

### `vim.pack` / Native Neovim 0.11+

Add `editors/nvim` to your runtimepath and call:

```lua
require("zest").setup({
  zest_path = "zest",
  lsp = {
    enable = true,
    inlay_hints = true,
  },
  format_on_save = true,
})
```

## Commands

- `:ZestCheck [args...]` — runs `zest check` on the current buffer (or given path/args)
- `:ZestTest[!] [args...]` — runs `zest test` on the current buffer (or given args); add `!` to open the output window on pass
- `:ZestDoc [args...]` — runs `zest doc` for a symbol, current file, or generator flags (e.g. `:ZestDoc std.zest.SlotMap`)
- `:ZestExplain [code]` — explains a diagnostic code (e.g. `:ZestExplain leak`) or lists all codes
- `:ZestFmt` — formats the current `.zest` buffer via `zest lsp` or `zest fmt --stdin`
- `:ZestLspRestart` — cleanly stops and restarts `zest lsp`
- `:ZestInlayHints[!]` — toggles Core `.zest` ownership inlay hints (`vim.lsp.inlay_hint`) for the current buffer (or globally with `!`)
