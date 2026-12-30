-- Neovim integration for Zest 0.4 (.zest): native LSP (`zest lsp`),
-- ownership inlay hints, `:ZestCheck`, `:ZestTest`, `:ZestDoc`,
-- `:ZestExplain`, `:ZestFmt`, `:ZestLspRestart`, `:ZestInlayHints`,
-- and optional format-on-save.
local M = {}

local defaults = {
  zest_path = "zest",
  lsp = {
    enable = true,
    inlay_hints = true,
    on_attach = nil,
    capabilities = nil,
  },
  format_on_save = false,
}

local active_cfg = nil
local lsp_mode = nil -- "native" | "lspconfig" | "fallback" | nil
local scratch_bufs = {}

--- Merges user options onto default plugin configuration without mutating `defaults`.
local function merge_opts(opts)
  return vim.tbl_deep_extend("force", {}, defaults, opts or {})
end

--- Finds the Zest project root by walking upward from `fname` for standard
--- build/VCS markers. Normalizes nil or empty `fname` (unnamed buffers) to
--- `vim.fn.getcwd()` so `vim.fs.root` / `vim.fs.find` never receive an empty path.
local function find_root_dir(fname)
  local start_path = (type(fname) == "string" and fname ~= "") and fname or vim.fn.getcwd()
  local markers = { "build.zig.zon", "build.zig", ".git" }
  if vim.fs and vim.fs.root then
    return vim.fs.root(start_path, markers) or vim.fn.getcwd()
  end
  local found = vim.fs.find(markers, { path = start_path, upward = true })[1]
  return found and vim.fs.dirname(found) or vim.fn.getcwd()
end

--- Runs `cfg.zest_path` with `sub_args` (and optional `stdin`) safely.
--- Verifies `vim.fn.executable` and wraps `vim.fn.systemlist` in `pcall` so a
--- missing or unexecutable `zest` binary reports a clean ERROR notification
--- instead of crashing with an uncaught `Vim:E475` exception.
local function run_zest_cmd(cfg, sub_args, stdin)
  local bin = (cfg and cfg.zest_path) or defaults.zest_path
  if vim.fn.executable(bin) ~= 1 then
    vim.notify(
      string.format("Zest: executable '%s' not found (verify opts.zest_path or PATH)", bin),
      vim.log.levels.ERROR
    )
    return false, nil, -1
  end

  local argv = { bin }
  vim.list_extend(argv, sub_args)

  local ok, output
  if stdin ~= nil then
    ok, output = pcall(vim.fn.systemlist, argv, stdin)
  else
    ok, output = pcall(vim.fn.systemlist, argv)
  end

  if not ok then
    vim.notify(
      string.format("Zest: failed to run '%s': %s", table.concat(argv, " "), tostring(output)),
      vim.log.levels.ERROR
    )
    return false, nil, -1
  end

  return true, output, vim.v.shell_error
end

--- Returns the current buffer's filesystem path only when it is a regular file
--- buffer (`buftype == ""`) with a non-empty name. Virtual/scratch buffers
--- (such as `ZestDoc:` output splits) return `nil` so CLI commands never pass
--- synthetic buffer names as source file paths.
local function current_file_target()
  if vim.bo.buftype ~= "" then
    return nil
  end
  local target = vim.api.nvim_buf_get_name(0)
  if target == "" then
    return nil
  end
  return target
end

--- Returns active `zest` LSP clients across Neovim 0.10 and 0.11+ APIs.
local function get_zest_clients(filter)
  local opts = vim.tbl_extend("force", { name = "zest" }, filter or {})
  if vim.lsp and vim.lsp.get_clients then
    return vim.lsp.get_clients(opts)
  end
  if vim.lsp and vim.lsp.get_active_clients then
    return vim.lsp.get_active_clients(opts)
  end
  return {}
end

--- Safely checks whether an LSP client advertises `method` without raising if
--- the client disconnected concurrently.
local function client_supports_method(client, method)
  if not client or not client.supports_method then
    return false
  end
  local ok, supported = pcall(client.supports_method, client, method)
  return ok and supported == true
end

--- Displays command output in a reusable, read-only bottom scratch buffer keyed
--- by `title`. Registers a one-shot `BufWipeout` autocmd so closing/wiping the
--- scratch buffer prunes its entry from `scratch_bufs` and prevents table leaks.
local function show_scratch(title, lines)
  local existing = scratch_bufs[title]
  local buf
  if existing and vim.api.nvim_buf_is_valid(existing) then
    buf = existing
    local win = vim.fn.bufwinid(buf)
    if win ~= -1 then
      vim.api.nvim_set_current_win(win)
    else
      vim.cmd("botright split")
      vim.api.nvim_win_set_buf(0, buf)
    end
  else
    vim.cmd("botright new")
    buf = vim.api.nvim_get_current_buf()
    scratch_bufs[title] = buf
    vim.bo[buf].buftype = "nofile"
    vim.bo[buf].bufhidden = "wipe"
    vim.bo[buf].swapfile = false
    vim.bo[buf].filetype = "markdown"
    pcall(vim.api.nvim_buf_set_name, buf, title)
    vim.keymap.set("n", "q", "<cmd>close<cr>", { buffer = buf, silent = true })
    vim.api.nvim_create_autocmd("BufWipeout", {
      buffer = buf,
      once = true,
      callback = function()
        if scratch_bufs[title] == buf then
          scratch_bufs[title] = nil
        end
      end,
    })
  end

  vim.bo[buf].modifiable = true
  vim.api.nvim_buf_set_lines(buf, 0, -1, false, lines)
  vim.bo[buf].modifiable = false
end

--- Enables Neovim inlay hints automatically on `LspAttach` for `zest` clients
--- when `cfg.lsp.inlay_hints` is true.
local function setup_inlay_hints_attach(cfg)
  local group = vim.api.nvim_create_augroup("ZestLspInlayHints", { clear = true })
  if not cfg.lsp.inlay_hints then
    return
  end

  vim.api.nvim_create_autocmd("LspAttach", {
    group = group,
    callback = function(args)
      if not (vim.lsp and vim.lsp.inlay_hint and vim.lsp.inlay_hint.enable) then
        return
      end
      local client = vim.lsp.get_client_by_id and vim.lsp.get_client_by_id(args.data.client_id)
      if not client or client.name ~= "zest" then
        return
      end
      if client_supports_method(client, "textDocument/inlayHint") then
        pcall(vim.lsp.inlay_hint.enable, true, { bufnr = args.buf })
      end
    end,
  })
end

--- Configures `zest lsp` via native Neovim 0.11+ `vim.lsp.config`/`enable`,
--- `nvim-lspconfig`, or a zero-plugin `vim.lsp.start` fallback.
--- Always clears both `ZestLspInlayHints` and `ZestLspFallback` augroups first
--- so re-calling `setup({ lsp = { enable = false } })` leaves zero stale autocmds.
local function setup_lsp(cfg)
  local prev_mode = lsp_mode
  lsp_mode = nil
  vim.api.nvim_create_augroup("ZestLspInlayHints", { clear = true })
  vim.api.nvim_create_augroup("ZestLspFallback", { clear = true })
  if not cfg.lsp.enable then
    if prev_mode == "native" and vim.lsp and type(vim.lsp.enable) == "function" then
      pcall(vim.lsp.enable, "zest", false)
    end
    return
  end

  local cmd = { cfg.zest_path, "lsp" }
  local root_markers = { "build.zig.zon", "build.zig", ".git" }

  setup_inlay_hints_attach(cfg)

  -- 1. Neovim 0.11+ native `vim.lsp.config` + `vim.lsp.enable`.
  if vim.lsp and (type(vim.lsp.config) == "table" or type(vim.lsp.config) == "function") then
    if type(vim.lsp.enable) == "function" then
      local server_cfg = {
        cmd = cmd,
        filetypes = { "zest" },
        root_markers = root_markers,
      }
      if cfg.lsp.on_attach then
        server_cfg.on_attach = cfg.lsp.on_attach
      end
      if cfg.lsp.capabilities then
        server_cfg.capabilities = cfg.lsp.capabilities
      end
      vim.lsp.config("zest", server_cfg)
      vim.lsp.enable("zest")
      lsp_mode = "native"
      return
    end
  end

  -- 2. Fallback for Neovim 0.10 with nvim-lspconfig.
  local ok_lspconfig, lspconfig = pcall(require, "lspconfig")
  local ok_configs, configs = pcall(require, "lspconfig.configs")
  if ok_lspconfig and ok_configs then
    if not configs.zest then
      configs.zest = {
        default_config = {
          cmd = cmd,
          filetypes = { "zest" },
          root_dir = find_root_dir,
          single_file_support = true,
        },
      }
    end
    lspconfig.zest.setup({
      cmd = cmd,
      on_attach = cfg.lsp.on_attach,
      capabilities = cfg.lsp.capabilities,
    })
    lsp_mode = "lspconfig"
    return
  end

  -- 3. Zero-plugin fallback via `vim.lsp.start`.
  local group = vim.api.nvim_create_augroup("ZestLspFallback", { clear = true })
  vim.api.nvim_create_autocmd("FileType", {
    group = group,
    pattern = "zest",
    callback = function(args)
      vim.lsp.start({
        name = "zest",
        cmd = cmd,
        root_dir = find_root_dir(args.file),
        on_attach = cfg.lsp.on_attach,
        capabilities = cfg.lsp.capabilities,
      }, { bufnr = args.buf })
    end,
  })
  lsp_mode = "fallback"
end

--- Stops active `zest` LSP clients and re-attaches them across all loaded
--- `filetype == "zest"` buffers (even when invoked from a non-zest buffer such
--- as a scratch split). Re-checks `active_cfg.lsp.enable` inside the deferred
--- callback so disabling LSP before the timer fires does not respawn a server.
local function restart_lsp(cfg)
  if not cfg or not cfg.lsp.enable then
    vim.notify("ZestLspRestart: LSP is disabled (lsp.enable = false)", vim.log.levels.WARN)
    return
  end

  local clients = get_zest_clients()
  for _, client in ipairs(clients) do
    if type(client.stop) == "function" then
      pcall(client.stop, client)
    elseif vim.lsp and vim.lsp.stop_client then
      pcall(vim.lsp.stop_client, client.id)
    end
  end

  if lsp_mode == "native" and vim.lsp and type(vim.lsp.enable) == "function" then
    pcall(vim.lsp.enable, "zest", false)
    vim.defer_fn(function()
      if not (active_cfg and active_cfg.lsp and active_cfg.lsp.enable) then
        return
      end
      pcall(vim.lsp.enable, "zest", true)
    end, 150)
  else
    local zest_bufs = {}
    for _, buf in ipairs(vim.api.nvim_list_bufs()) do
      if vim.api.nvim_buf_is_loaded(buf) and vim.bo[buf].filetype == "zest" then
        table.insert(zest_bufs, buf)
      end
    end

    if #zest_bufs > 0 then
      vim.defer_fn(function()
        if not (active_cfg and active_cfg.lsp and active_cfg.lsp.enable) then
          return
        end
        local cur_cfg = active_cfg
        for _, buf in ipairs(zest_bufs) do
          if vim.api.nvim_buf_is_valid(buf) and vim.api.nvim_buf_is_loaded(buf) and vim.bo[buf].filetype == "zest" then
            local file = vim.api.nvim_buf_get_name(buf)
            vim.lsp.start({
              name = "zest",
              cmd = { cur_cfg.zest_path, "lsp" },
              root_dir = find_root_dir(file),
              on_attach = cur_cfg.lsp.on_attach,
              capabilities = cur_cfg.lsp.capabilities,
            }, { bufnr = buf })
          end
        end
      end, 150)
    end
  end

  vim.notify("ZestLspRestart: restarting Zest Language Server", vim.log.levels.INFO)
end

--- Toggles Core `.zest` ownership inlay hints for the current buffer (or globally
--- when invoked with `!`).
local function toggle_inlay_hints(global_toggle)
  if not (vim.lsp and vim.lsp.inlay_hint and vim.lsp.inlay_hint.enable) then
    vim.notify("ZestInlayHints requires Neovim 0.10+ with vim.lsp.inlay_hint", vim.log.levels.WARN)
    return
  end

  local filter = global_toggle and nil or { bufnr = 0 }
  local currently_enabled = false
  if type(vim.lsp.inlay_hint.is_enabled) == "function" then
    currently_enabled = vim.lsp.inlay_hint.is_enabled(filter)
  end

  local next_state = not currently_enabled
  vim.lsp.inlay_hint.enable(next_state, filter)
  vim.notify(
    string.format(
      "Zest inlay hints %s (%s)",
      next_state and "enabled" or "disabled",
      global_toggle and "global" or "buffer"
    ),
    vim.log.levels.INFO
  )
end

--- Registers all `:Zest*` user commands using `run_zest_cmd` and `current_file_target`
--- so missing binaries and virtual/scratch buffers are handled safely.
local function setup_commands(cfg)
  vim.api.nvim_create_user_command("ZestCheck", function(cmd_opts)
    local sub_args = { "check" }
    local label
    if #cmd_opts.fargs > 0 then
      vim.list_extend(sub_args, cmd_opts.fargs)
      label = table.concat(cmd_opts.fargs, " ")
    else
      local target = current_file_target()
      if not target then
        vim.notify("ZestCheck: current buffer is not a saved file", vim.log.levels.WARN)
        return
      end
      table.insert(sub_args, target)
      label = target
    end

    local ok, output, exit_code = run_zest_cmd(active_cfg or cfg, sub_args)
    if not ok then
      return
    end
    if exit_code == 0 then
      vim.notify("ZestCheck: OK (" .. label .. ")", vim.log.levels.INFO)
    else
      show_scratch("ZestCheck: " .. label, output)
    end
  end, { nargs = "*", complete = "file", desc = "Run `zest check` on the current file or given arguments" })

  vim.api.nvim_create_user_command("ZestTest", function(cmd_opts)
    local sub_args = { "test" }
    local label
    if #cmd_opts.fargs > 0 then
      vim.list_extend(sub_args, cmd_opts.fargs)
      label = table.concat(cmd_opts.fargs, " ")
    else
      local target = current_file_target()
      if not target then
        vim.notify("ZestTest: pass arguments or open a saved .zest file", vim.log.levels.WARN)
        return
      end
      table.insert(sub_args, target)
      label = target
    end

    local ok, output, exit_code = run_zest_cmd(active_cfg or cfg, sub_args)
    if not ok then
      return
    end
    if exit_code == 0 then
      if cmd_opts.bang then
        show_scratch("ZestTest: " .. label, #output > 0 and output or { "All tests passed." })
      else
        vim.notify("ZestTest: PASS (" .. label .. ")", vim.log.levels.INFO)
      end
    else
      show_scratch("ZestTest: " .. label, output)
    end
  end, {
    nargs = "*",
    bang = true,
    complete = "file",
    desc = "Run `zest test` on the current file or given arguments (use ! to show output on pass)",
  })

  vim.api.nvim_create_user_command("ZestDoc", function(cmd_opts)
    local sub_args = { "doc" }
    local label
    if #cmd_opts.fargs > 0 then
      vim.list_extend(sub_args, cmd_opts.fargs)
      label = table.concat(cmd_opts.fargs, " ")
    else
      local target = current_file_target()
      if target then
        table.insert(sub_args, target)
        label = target
      else
        label = "workspace"
      end
    end

    local ok, output, exit_code = run_zest_cmd(active_cfg or cfg, sub_args)
    if not ok then
      return
    end
    if exit_code ~= 0 and #output == 0 then
      vim.notify("ZestDoc failed (exit " .. tostring(exit_code) .. ")", vim.log.levels.ERROR)
      return
    end
    show_scratch("ZestDoc: " .. label, #output > 0 and output or { "(no output)" })
  end, { nargs = "*", complete = "file", desc = "Run `zest doc` for a symbol, file, or generator flags" })

  vim.api.nvim_create_user_command("ZestExplain", function(cmd_opts)
    local sub_args = { "explain" }
    if #cmd_opts.fargs > 0 then
      vim.list_extend(sub_args, cmd_opts.fargs)
    else
      table.insert(sub_args, "--list")
    end

    local ok, output = run_zest_cmd(active_cfg or cfg, sub_args)
    if not ok then
      return
    end
    local title = #cmd_opts.fargs > 0 and ("ZestExplain: " .. table.concat(cmd_opts.fargs, " "))
      or "ZestExplain: list"
    show_scratch(title, output)
  end, { nargs = "?", desc = "Explain a Zest diagnostic code (`zest explain`)" })

  vim.api.nvim_create_user_command("ZestFmt", function()
    local clients = get_zest_clients({ bufnr = 0 })
    if #clients > 0 then
      vim.lsp.buf.format({ bufnr = 0, name = "zest" })
      return
    end
    local buf = vim.api.nvim_get_current_buf()
    local view = vim.fn.winsaveview()
    local src = table.concat(vim.api.nvim_buf_get_lines(buf, 0, -1, false), "\n") .. "\n"
    local ok, formatted, exit_code = run_zest_cmd(active_cfg or cfg, { "fmt", "--stdin" }, src)
    if not ok then
      return
    end
    if exit_code == 0 then
      vim.api.nvim_buf_set_lines(buf, 0, -1, false, formatted)
      vim.fn.winrestview(view)
    else
      vim.notify("ZestFmt failed:\n" .. table.concat(formatted, "\n"), vim.log.levels.ERROR)
    end
  end, { desc = "Format the current Zest buffer" })

  vim.api.nvim_create_user_command("ZestLspRestart", function()
    restart_lsp(active_cfg or cfg)
  end, { desc = "Restart the built-in Zest Language Server (`zest lsp`)" })

  vim.api.nvim_create_user_command("ZestInlayHints", function(cmd_opts)
    toggle_inlay_hints(cmd_opts.bang)
  end, {
    bang = true,
    desc = "Toggle Zest ownership inlay hints for the current buffer (or globally with !)",
  })
end

--- Entrypoint for configuring the Zest Neovim plugin. Safe to call multiple
--- times (e.g. toggling `lsp.enable` or `format_on_save` dynamically).
function M.setup(opts)
  local cfg = merge_opts(opts)
  active_cfg = cfg

  if vim.treesitter and vim.treesitter.language and vim.treesitter.language.register then
    pcall(vim.treesitter.language.register, "zig", "zest")
  end

  setup_lsp(cfg)
  setup_commands(cfg)

  local fmt_group = vim.api.nvim_create_augroup("ZestFormatOnSave", { clear = true })
  if cfg.format_on_save then
    vim.api.nvim_create_autocmd("BufWritePre", {
      group = fmt_group,
      pattern = "*.zest",
      callback = function(args)
        local clients = get_zest_clients({ bufnr = args.buf })
        if #clients > 0 then
          vim.lsp.buf.format({ bufnr = args.buf, name = "zest", timeout_ms = 2000 })
        end
      end,
    })
  end
end

return M
