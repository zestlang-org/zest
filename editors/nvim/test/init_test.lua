-- Headless Neovim regression tests for `editors/nvim/lua/zest/init.lua`.
-- Run with:
--   nvim --headless -u NONE -l editors/nvim/test/init_test.lua

local script_path = debug.getinfo(1, "S").source:sub(2)
local nvim_root = vim.fn.fnamemodify(script_path, ":p:h:h")
vim.opt.runtimepath:prepend(nvim_root)

local passed = 0
local failed = 0

local function test(name, fn)
  local ok, err = pcall(fn)
  if ok then
    passed = passed + 1
    io.write("  PASS: " .. name .. "\n")
  else
    failed = failed + 1
    io.write("  FAIL: " .. name .. "\n    " .. tostring(err) .. "\n")
  end
end

local function assert_eq(actual, expected, msg)
  if actual ~= expected then
    error(
      string.format(
        "%s: expected %s, got %s",
        msg or "assertion failed",
        vim.inspect(expected),
        vim.inspect(actual)
      ),
      2
    )
  end
end

local function assert_true(cond, msg)
  if not cond then
    error(msg or "expected truthy value", 2)
  end
end

local function find_upvalue(fn, target_name, visited)
  visited = visited or {}
  if type(fn) ~= "function" or visited[fn] then
    return nil
  end
  visited[fn] = true
  local i = 1
  while true do
    local name, val = debug.getupvalue(fn, i)
    if not name then
      break
    end
    if name == target_name then
      return val
    end
    if type(val) == "function" then
      local found = find_upvalue(val, target_name, visited)
      if found ~= nil then
        return found
      end
    end
    i = i + 1
  end
  return nil
end

local zest = require("zest")

io.write("Running Neovim zest plugin regression tests...\n")

-- 1. Missing `zest` executable must notify cleanly at ERROR level instead of raising Vim:E475.
test("missing zest binary notifies ERROR instead of crashing with Vim:E475", function()
  local notifications = {}
  local orig_notify = vim.notify
  vim.notify = function(msg, level)
    table.insert(notifications, { msg = msg, level = level })
  end

  local ok_all, err_all = pcall(function()
    zest.setup({
      zest_path = "/nonexistent/zest-missing-bin-xyz",
      lsp = { enable = false },
    })

    -- Create a named file buffer for ZestCheck / ZestTest / ZestFmt
    vim.cmd("enew!")
    local buf = vim.api.nvim_get_current_buf()
    vim.api.nvim_buf_set_name(buf, "/tmp/zest_missing_bin_test.zest")
    vim.bo[buf].buftype = ""
    vim.api.nvim_buf_set_lines(buf, 0, -1, false, { "const x = 1;" })

    for _, cmd in ipairs({ "ZestCheck", "ZestTest", "ZestDoc", "ZestExplain", "ZestFmt" }) do
      notifications = {}
      local ok, cmd_err = pcall(vim.cmd, cmd)
      assert_true(ok, cmd .. " raised uncaught error: " .. tostring(cmd_err))
      assert_true(#notifications >= 1, cmd .. " should emit an ERROR notification")
      assert_eq(notifications[1].level, vim.log.levels.ERROR, cmd .. " notification level")
    end
  end)

  vim.notify = orig_notify
  if not ok_all then
    error(err_all, 0)
  end
end)

-- 2. Re-calling setup({ lsp = { enable = false } }) must clear ZestLspFallback augroup.
test("setup({ lsp = { enable = false } }) clears ZestLspFallback and ZestLspInlayHints augroups", function()
  local orig_config = vim.lsp.config
  local orig_enable = vim.lsp.enable
  -- Force fallback LSP mode by temporarily hiding Neovim 0.11 native LSP functions.
  vim.lsp.config = nil
  vim.lsp.enable = nil

  local ok, err = pcall(function()
    zest.setup({ lsp = { enable = true, inlay_hints = true } })
    local fb_on = vim.api.nvim_get_autocmds({ group = "ZestLspFallback" })
    assert_true(#fb_on >= 1, "expected ZestLspFallback autocmd when enabled in fallback mode")

    zest.setup({ lsp = { enable = false } })
    local fb_off = vim.api.nvim_get_autocmds({ group = "ZestLspFallback" })
    assert_eq(#fb_off, 0, "ZestLspFallback augroup must be cleared when lsp.enable = false")
    local ih_off = vim.api.nvim_get_autocmds({ group = "ZestLspInlayHints" })
    assert_eq(#ih_off, 0, "ZestLspInlayHints augroup must be cleared when lsp.enable = false")
  end)

  vim.lsp.config = orig_config
  vim.lsp.enable = orig_enable
  if not ok then
    error(err, 0)
  end
end)

-- 3. :ZestLspRestart from a non-zest buffer re-attaches all loaded zest buffers with { bufnr = b },
--    handles empty buffer names in find_root_dir, and respects lsp.enable = false before timer fires.
test("ZestLspRestart re-attaches all loaded zest buffers from a non-zest buffer and checks active_cfg", function()
  local orig_config = vim.lsp.config
  local orig_enable = vim.lsp.enable
  local orig_start = vim.lsp.start
  local orig_notify = vim.notify

  vim.lsp.config = nil
  vim.lsp.enable = nil
  vim.notify = function() end

  local start_calls = {}
  vim.lsp.start = function(config, opts)
    table.insert(start_calls, { config = config, opts = opts })
    return 1
  end

  local ok, err = pcall(function()
    zest.setup({ zest_path = "zest", lsp = { enable = true } })

    -- Open two loaded zest buffers (one named, one unnamed to also exercise empty fname in find_root_dir)
    vim.cmd("enew!")
    local buf1 = vim.api.nvim_get_current_buf()
    vim.api.nvim_buf_set_name(buf1, "/tmp/zest_restart_a.zest")
    vim.bo[buf1].filetype = "zest"

    vim.cmd("new")
    local buf2 = vim.api.nvim_get_current_buf()
    vim.api.nvim_buf_set_lines(buf2, 0, -1, false, { "const x = 1;" })
    vim.bo[buf2].filetype = "zest"

    -- Switch to a non-zest scratch buffer in another split before invoking :ZestLspRestart
    vim.cmd("new")
    local scratch = vim.api.nvim_get_current_buf()
    vim.bo[scratch].buftype = "nofile"
    vim.bo[scratch].filetype = "markdown"

    assert_true(vim.api.nvim_buf_is_loaded(buf1), "buf1 should be loaded")
    assert_true(vim.api.nvim_buf_is_loaded(buf2), "buf2 should be loaded")

    start_calls = {}
    vim.cmd("ZestLspRestart")
    vim.wait(300, function()
      return #start_calls >= 2
    end, 10)

    local attached = {}
    for _, call in ipairs(start_calls) do
      assert_true(type(call.opts) == "table" and call.opts.bufnr ~= nil, "vim.lsp.start must pass { bufnr = b }")
      assert_true(type(call.config.root_dir) == "string" and call.config.root_dir ~= "", "root_dir must be non-empty")
      attached[call.opts.bufnr] = true
    end
    assert_true(attached[buf1], "named zest buffer must be re-attached")
    assert_true(attached[buf2], "unnamed zest buffer must be re-attached")

    -- Now trigger :ZestLspRestart and immediately disable LSP before the 150ms deferred callback runs.
    start_calls = {}
    vim.cmd("ZestLspRestart")
    zest.setup({ lsp = { enable = false } })
    vim.wait(250, function()
      return #start_calls > 0
    end, 10)
    assert_eq(#start_calls, 0, "deferred restart must not start LSP after lsp.enable = false")

    pcall(vim.api.nvim_buf_delete, buf1, { force = true })
    pcall(vim.api.nvim_buf_delete, buf2, { force = true })
    pcall(vim.api.nvim_buf_delete, scratch, { force = true })
  end)

  vim.lsp.config = orig_config
  vim.lsp.enable = orig_enable
  vim.lsp.start = orig_start
  vim.notify = orig_notify
  if not ok then
    error(err, 0)
  end
end)

-- 4. :ZestCheck / :ZestTest / :ZestDoc guard against virtual/scratch buffers (buftype ~= "").
test("ZestCheck, ZestTest, and ZestDoc guard against virtual/scratch buffers", function()
  local orig_notify = vim.notify
  local orig_executable = vim.fn.executable
  local orig_systemlist = vim.fn.systemlist

  local notifications = {}
  local system_calls = {}
  vim.notify = function(msg, level)
    table.insert(notifications, { msg = msg, level = level })
  end
  vim.fn.executable = function()
    return 1
  end
  vim.fn.systemlist = function(argv)
    table.insert(system_calls, argv)
    return { "ok" }
  end

  local ok, err = pcall(function()
    zest.setup({ zest_path = "zest", lsp = { enable = false } })

    vim.cmd("enew!")
    local buf = vim.api.nvim_get_current_buf()
    vim.bo[buf].buftype = "nofile"
    pcall(vim.api.nvim_buf_set_name, buf, "ZestDoc: scratch")

    -- ZestCheck on a scratch buffer must warn and NOT call systemlist.
    notifications = {}
    system_calls = {}
    vim.cmd("ZestCheck")
    assert_eq(#system_calls, 0, "ZestCheck must not run on scratch buffer")
    assert_true(#notifications >= 1 and notifications[1].level == vim.log.levels.WARN, "ZestCheck should warn")

    -- ZestTest on a scratch buffer must warn and NOT call systemlist.
    notifications = {}
    system_calls = {}
    vim.cmd("ZestTest")
    assert_eq(#system_calls, 0, "ZestTest must not run on scratch buffer")
    assert_true(#notifications >= 1 and notifications[1].level == vim.log.levels.WARN, "ZestTest should warn")

    -- ZestDoc on a scratch buffer must NOT pass the scratch buffer name; it falls back to workspace `zest doc`.
    system_calls = {}
    vim.cmd("ZestDoc")
    assert_eq(#system_calls, 1, "ZestDoc should fall back to workspace doc")
    assert_eq(#system_calls[1], 2, "ZestDoc on scratch buffer must run { 'zest', 'doc' } without scratch name")
    assert_eq(system_calls[1][2], "doc", "ZestDoc subcommand")
  end)

  vim.notify = orig_notify
  vim.fn.executable = orig_executable
  vim.fn.systemlist = orig_systemlist
  if not ok then
    error(err, 0)
  end
end)

-- 5. BufWipeout prunes `scratch_bufs` entries so wiped scratch buffers never leak.
test("BufWipeout prunes scratch_bufs entries cleanly", function()
  local orig_executable = vim.fn.executable
  local orig_systemlist = vim.fn.systemlist
  local orig_notify = vim.notify
  vim.notify = function() end
  vim.fn.executable = function()
    return 1
  end
  vim.fn.systemlist = function()
    return { "zest.core.leak: owned value dropped without deinit" }
  end

  local ok, err = pcall(function()
    zest.setup({ zest_path = "zest", lsp = { enable = false } })
    vim.cmd("ZestExplain leak")
    local scratch_buf = vim.api.nvim_get_current_buf()
    assert_eq(vim.bo[scratch_buf].buftype, "nofile", "expected scratch buffer")

    local scratch_bufs = find_upvalue(zest.setup, "scratch_bufs")
    assert_true(type(scratch_bufs) == "table", "could not inspect scratch_bufs upvalue")
    assert_eq(scratch_bufs["ZestExplain: leak"], scratch_buf, "scratch buffer should be tracked")

    vim.cmd("bwipeout! " .. scratch_buf)
    assert_eq(scratch_bufs["ZestExplain: leak"], nil, "BufWipeout must prune scratch_bufs entry")
  end)

  vim.notify = orig_notify
  vim.fn.executable = orig_executable
  vim.fn.systemlist = orig_systemlist
  if not ok then
    error(err, 0)
  end
end)

-- 6. Native mode ZestLspRestart also skips re-enabling if LSP is disabled before the timer fires.
test("native mode ZestLspRestart respects lsp.enable = false before deferred re-enable", function()
  local orig_config = vim.lsp.config
  local orig_enable = vim.lsp.enable
  local orig_notify = vim.notify
  vim.notify = function() end

  local enable_calls = {}
  vim.lsp.config = function() end
  vim.lsp.enable = function(name, enabled)
    table.insert(enable_calls, { name = name, enabled = enabled })
  end

  local ok, err = pcall(function()
    zest.setup({ zest_path = "zest", lsp = { enable = true } })
    enable_calls = {}
    vim.cmd("ZestLspRestart")
    -- Immediately disable LSP before the 150ms deferred callback runs.
    zest.setup({ zest_path = "zest", lsp = { enable = false } })
    vim.wait(250, function()
      return false
    end, 10)
    for _, call in ipairs(enable_calls) do
      assert_true(call.enabled ~= true, "native deferred restart must not re-enable after lsp.enable = false")
    end
  end)

  vim.lsp.config = orig_config
  vim.lsp.enable = orig_enable
  vim.notify = orig_notify
  if not ok then
    error(err, 0)
  end
end)

io.write(string.format("Neovim zest tests: %d passed, %d failed\n", passed, failed))
if failed > 0 then
  os.exit(1)
end
