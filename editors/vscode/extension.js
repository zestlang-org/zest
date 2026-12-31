// VS Code extension entrypoint for Zest (.zest, .zig, and .zon) using the built-in
// `zest lsp` and CLI commands (`check`, `test`, `doc`, `explain`).
"use strict";

const cp = require("child_process");
const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { LanguageClient, State } = require("vscode-languageclient/node");

const MAX_BUFFER_BYTES = 4 * 1024 * 1024;
const STATUS_BAR_COMMAND = "zest._statusBarAction";
const MODULE_NOT_FOUND_RE = /no module named '[^']+' available within module 'test'/;
const WORKSPACE_TEST_GLOB = "**/*.{zest,zig}";
const WORKSPACE_TEST_EXCLUDE = "**/{.git,.zig-cache,zest-out,zig-out,.tmp,node_modules}/**";
const EXCLUDED_DIR_NAMES = new Set([
  ".git",
  ".zig-cache",
  "zest-out",
  "zig-out",
  ".tmp",
  "node_modules",
]);

// Extension-scoped runtime state, reset cleanly on deactivate().
let client = null;
let clientStateListener = null;
let outputChannel = null;
let statusBarItem = null;
let statusState = "idle"; // "idle" | "starting" | "running" | "disabled" | "error"
let isStopping = false;
let isDeactivating = false;
let lifecyclePromise = null;
let testController = null;
let debugBinaryCounter = 0;
const testItemMeta = new Map();
const fileSyncGen = new Map();
const activeDebugBinaries = new Set();
const activeControllers = new Set();

/**
 * Returns `true` when `languageId` identifies a document handled by this extension
 * (`.zest`, `.zig`, or `.zon`, the latter two sharing the `"zig"` language ID).
 * Centralizing this check keeps LSP routing, CLI commands, and format-on-save consistent.
 */
function isZestOrZigLanguage(languageId) {
  return languageId === "zest" || languageId === "zig";
}

/**
 * Returns `true` when `document` represents a `.zon` data file (such as `build.zig.zon`).
 * Because `.zon` shares the `"zig"` language ID for syntax highlighting and `zest lsp`
 * formatting/diagnostics, CLI subcommands (`check`, `test`, `doc`) must detect `.zon`
 * and fall back to workspace-level invocation instead of passing the `.zon` path directly.
 */
function isZonDocument(document) {
  if (!document || !document.uri || typeof document.uri.fsPath !== "string") {
    return false;
  }
  return path.extname(document.uri.fsPath).toLowerCase() === ".zon";
}

/**
 * Returns the configured path to the `zest` executable (falling back to `"zest"`).
 */
function getZestPath() {
  const configured = vscode.workspace.getConfiguration("zest").get("path", "zest");
  return typeof configured === "string" && configured.trim().length > 0
    ? configured.trim()
    : "zest";
}

/**
 * Tokenizes a CLI argument string into an argv array without invoking a shell.
 * Supports single quotes, double quotes, and backslash escapes outside single quotes.
 * Throws an Error on unclosed quotes so callers can report a clear message.
 */
function splitArgs(input) {
  const args = [];
  let current = "";
  let inSingle = false;
  let inDouble = false;
  let hasToken = false;

  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i];

    if (inSingle) {
      if (ch === "'") {
        inSingle = false;
      } else {
        current += ch;
      }
      continue;
    }

    if (inDouble) {
      if (ch === "\\") {
        if (i + 1 >= input.length) {
          throw new Error("Trailing backslash inside double-quoted argument.");
        }
        const next = input[i + 1];
        if (next === "\"" || next === "\\" || next === "$" || next === "`") {
          current += next;
          i += 1;
        } else {
          current += ch;
        }
      } else if (ch === "\"") {
        inDouble = false;
      } else {
        current += ch;
      }
      continue;
    }

    if (/\s/.test(ch)) {
      if (hasToken) {
        args.push(current);
        current = "";
        hasToken = false;
      }
      continue;
    }

    if (ch === "'") {
      inSingle = true;
      hasToken = true;
      continue;
    }

    if (ch === "\"") {
      inDouble = true;
      hasToken = true;
      continue;
    }

    if (ch === "\\") {
      if (i + 1 >= input.length) {
        throw new Error("Trailing backslash in argument list.");
      }
      current += input[i + 1];
      hasToken = true;
      i += 1;
      continue;
    }

    current += ch;
    hasToken = true;
  }

  if (inSingle || inDouble) {
    throw new Error("Unclosed quote in argument list.");
  }

  if (hasToken) {
    args.push(current);
  }

  return args;
}

/**
 * Updates the VS Code Status Bar indicator to reflect the current `zest lsp` state.
 */
function setStatusBarState(nextState, detail) {
  statusState = nextState;
  if (!statusBarItem) return;

  statusBarItem.command = STATUS_BAR_COMMAND;

  switch (nextState) {
    case "starting":
      statusBarItem.text = "$(sync~spin) Zest LSP";
      statusBarItem.tooltip = detail || "Starting Zest Language Server...";
      statusBarItem.backgroundColor = undefined;
      break;
    case "running":
      statusBarItem.text = "$(flame) Zest LSP";
      statusBarItem.tooltip = detail || "Zest Language Server is running. Click to restart.";
      statusBarItem.backgroundColor = undefined;
      break;
    case "disabled":
      statusBarItem.text = "$(circle-slash) Zest LSP";
      statusBarItem.tooltip =
        detail || "Zest Language Server is disabled (zest.lsp.enable = false).";
      statusBarItem.backgroundColor = undefined;
      break;
    case "error":
      statusBarItem.text = "$(error) Zest LSP";
      statusBarItem.tooltip =
        detail || "Zest Language Server stopped with an error. Click to view output or restart.";
      statusBarItem.backgroundColor =
        typeof vscode.ThemeColor === "function"
          ? new vscode.ThemeColor("statusBarItem.errorBackground")
          : undefined;
      break;
    default:
      statusBarItem.text = "$(flame) Zest LSP";
      statusBarItem.tooltip = "Zest Language Server";
      statusBarItem.backgroundColor = undefined;
      break;
  }

  statusBarItem.show();
}

/**
 * Resolves the workspace root directory for a given file URI or the active workspace.
 * Non-file URIs (such as `untitled:` unsaved buffers) never fall back to `path.dirname(fsPath)`
 * because their `fsPath` is not a real filesystem location.
 */
function resolveWorkspaceRoot(fileUri) {
  const isFileUri = Boolean(fileUri && fileUri.scheme === "file");
  if (isFileUri && typeof vscode.workspace.getWorkspaceFolder === "function") {
    const folder = vscode.workspace.getWorkspaceFolder(fileUri);
    if (folder && folder.uri && folder.uri.fsPath) {
      return folder.uri.fsPath;
    }
  }
  const folders = vscode.workspace.workspaceFolders;
  if (Array.isArray(folders) && folders.length > 0 && folders[0].uri && folders[0].uri.fsPath) {
    return folders[0].uri.fsPath;
  }
  if (isFileUri && fileUri.fsPath) {
    return path.dirname(fileUri.fsPath);
  }
  return undefined;
}

/**
 * Safely runs `zest` via `child_process.execFile` (zero shell invocation) with
 * optional progress notification, cancellation via AbortController, and OutputChannel logging.
 */
async function runZestCommand(args, options = {}) {
  const command = getZestPath();
  const title = options.title || `Running ${command} ${args.join(" ")}`;
  const cwd = options.cwd || resolveWorkspaceRoot(options.fileUri);
  const logToOutputChannel = options.logToOutputChannel !== false;

  const execute = (cancellationToken) =>
    new Promise((resolve) => {
      if (cancellationToken && cancellationToken.isCancellationRequested) {
        resolve({ ok: false, cancelled: true, stdout: "", stderr: "", err: null });
        return;
      }

      const controller = new AbortController();
      activeControllers.add(controller);

      let cancelSub = null;
      if (cancellationToken && typeof cancellationToken.onCancellationRequested === "function") {
        cancelSub = cancellationToken.onCancellationRequested(() => {
          controller.abort();
        });
      }

      if (logToOutputChannel && outputChannel) {
        if (options.clearOutput !== false) {
          outputChannel.clear();
        }
        outputChannel.appendLine(`> ${command} ${args.join(" ")}`);
      }

      try {
        cp.execFile(
          command,
          args,
          {
            cwd,
            maxBuffer: MAX_BUFFER_BYTES,
            signal: controller.signal,
            windowsHide: true,
          },
          (err, stdout, stderr) => {
            activeControllers.delete(controller);
            if (cancelSub && typeof cancelSub.dispose === "function") {
              cancelSub.dispose();
            }

            if (logToOutputChannel && outputChannel) {
              if (stdout) outputChannel.append(stdout);
              if (stderr) outputChannel.append(stderr);
            }

            const cancelled =
              controller.signal.aborted ||
              (err && (err.name === "AbortError" || err.code === "ABORT_ERR"));

            if (cancelled) {
              if (logToOutputChannel && outputChannel) {
                outputChannel.appendLine("\n[zest] Command cancelled.");
                outputChannel.show(true);
              }
              resolve({ ok: false, cancelled: true, stdout, stderr, err });
              return;
            }

            if (err) {
              if (logToOutputChannel && outputChannel) {
                if (err.code === "ENOENT") {
                  outputChannel.appendLine(
                    `\nFailed to execute '${command}': binary not found. Verify 'zest.path' in Settings.`
                  );
                } else if (!stdout && !stderr) {
                  outputChannel.appendLine(
                    `\nFailed to run '${command} ${args.join(" ")}': ${err.message}`
                  );
                }
                outputChannel.show(true);
              }
              resolve({ ok: false, cancelled: false, stdout, stderr, err });
              return;
            }

            if (logToOutputChannel && outputChannel && options.revealOnSuccess !== false) {
              outputChannel.show(true);
            }
            resolve({ ok: true, cancelled: false, stdout, stderr, err: null });
          }
        );
      } catch (syncErr) {
        activeControllers.delete(controller);
        if (cancelSub && typeof cancelSub.dispose === "function") {
          cancelSub.dispose();
        }
        if (logToOutputChannel && outputChannel) {
          outputChannel.appendLine(
            `\nFailed to spawn '${command} ${args.join(" ")}': ${syncErr.message}`
          );
          outputChannel.show(true);
        }
        resolve({ ok: false, cancelled: false, stdout: "", stderr: "", err: syncErr });
      }
    });

  if (
    options.showProgress !== false &&
    typeof vscode.window.withProgress === "function" &&
    vscode.ProgressLocation
  ) {
    return vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title,
        cancellable: true,
      },
      (_progress, token) => execute(token)
    );
  }

  return execute(options.cancellationToken || null);
}

/**
 * Stops the active LanguageClient cleanly and disposes its state listener.
 * Catches and logs `active.stop()` rejections so a crashed client cannot block
 * `restartClient()` or `deactivate()` from recovering.
 */
async function stopClient() {
  if (clientStateListener && typeof clientStateListener.dispose === "function") {
    clientStateListener.dispose();
  }
  clientStateListener = null;

  if (!client) return;

  const active = client;
  client = null;
  isStopping = true;
  try {
    await active.stop();
  } catch (err) {
    if (outputChannel) {
      outputChannel.appendLine(
        `Warning: error while stopping Zest Language Server: ${err && err.message ? err.message : String(err)}`
      );
    }
  } finally {
    isStopping = false;
  }
}

/**
 * Starts the built-in `zest lsp` LanguageClient for `.zest`, `.zig`, and `.zon` documents.
 * Guards against deactivation racing with `nextClient.start()` so an in-flight
 * start never leaks an orphan language server process.
 */
async function startClient() {
  if (isDeactivating) {
    return false;
  }

  const config = vscode.workspace.getConfiguration("zest");
  if (!config.get("lsp.enable", true)) {
    setStatusBarState("disabled");
    return false;
  }

  const command = getZestPath();
  // Omit `transport` on native `Executable` serverOptions: vscode-languageclient
  // already communicates over stdio by default, whereas setting
  // `TransportKind.stdio` makes it append `--stdio` onto `args`.
  const serverOptions = {
    command,
    args: ["lsp"],
  };

  const clientOptions = {
    documentSelector: [
      { scheme: "file", language: "zest" },
      { scheme: "untitled", language: "zest" },
      { scheme: "file", language: "zig" },
      { scheme: "untitled", language: "zig" },
    ],
    outputChannel,
  };

  setStatusBarState("starting");
  const nextClient = new LanguageClient(
    "zest-lsp",
    "Zest Language Server",
    serverOptions,
    clientOptions
  );

  // Track server lifecycle transitions so unexpected crashes surface in the status bar.
  const stateStopped = State && State.Stopped !== undefined ? State.Stopped : 1;
  const stateStarting = State && State.Starting !== undefined ? State.Starting : 3;
  const stateRunning = State && State.Running !== undefined ? State.Running : 2;

  if (typeof nextClient.onDidChangeState === "function") {
    clientStateListener = nextClient.onDidChangeState((event) => {
      if (!event || isDeactivating || client !== nextClient) return;
      if (event.newState === stateStarting) {
        setStatusBarState("starting");
      } else if (event.newState === stateRunning) {
        setStatusBarState("running");
      } else if (event.newState === stateStopped && !isStopping) {
        if (outputChannel) {
          outputChannel.appendLine("Zest Language Server stopped unexpectedly.");
        }
        setStatusBarState("error", "Zest Language Server crashed or stopped. Click to inspect or restart.");
      }
    });
  }

  client = nextClient;
  try {
    await nextClient.start();
    if (isDeactivating || client !== nextClient) {
      // Extension deactivated or client was superseded while `start()` was in flight:
      // stop the spawned instance immediately so no orphan `zest lsp` remains.
      if (client === nextClient) {
        await stopClient();
      } else {
        try {
          await nextClient.stop();
        } catch (stopErr) {
          if (outputChannel) {
            outputChannel.appendLine(
              `Warning: error stopping superseded Zest Language Server: ${stopErr && stopErr.message ? stopErr.message : String(stopErr)}`
            );
          }
        }
      }
      return false;
    }
    if (statusState !== "error") {
      setStatusBarState("running");
    }
    return true;
  } catch (err) {
    if (clientStateListener && typeof clientStateListener.dispose === "function") {
      clientStateListener.dispose();
    }
    clientStateListener = null;
    if (client === nextClient) {
      client = null;
    }
    if (!isDeactivating) {
      setStatusBarState("error", `Failed to start 'zest lsp': ${err.message}`);
    }
    throw err;
  }
}

/**
 * Serializes LSP start, restart, and deactivate operations so concurrent transitions
 * never spawn duplicate servers or null shared resources while a start is in flight.
 */
function runSerializedLifecycle(fn) {
  const next = (lifecyclePromise || Promise.resolve()).then(fn, fn);
  lifecyclePromise = next.catch(() => {});
  return next;
}

/**
 * Restarts `zest lsp` (or updates status if LSP is disabled in settings).
 */
async function restartClient() {
  return runSerializedLifecycle(async () => {
    if (isDeactivating) return;
    await stopClient();
    if (isDeactivating) return;
    try {
      const started = await startClient();
      if (isDeactivating) return;
      if (started) {
        vscode.window.showInformationMessage("Zest Language Server restarted.");
      } else {
        vscode.window.showInformationMessage(
          "Zest Language Server is disabled (enable 'zest.lsp.enable' to start it)."
        );
      }
    } catch (err) {
      if (outputChannel) {
        outputChannel.appendLine(`Failed to restart Zest Language Server: ${err.message}`);
        outputChannel.show(true);
      }
      if (!isDeactivating) {
        vscode.window.showErrorMessage(
          `Could not restart 'zest lsp': ${err.message}. Verify 'zest.path' in Settings.`
        );
      }
    }
  });
}

/**
 * Handles clicks on the Zest LSP status bar item: opens output and offers restart
 * when errored, or restarts the server directly when running.
 */
async function handleStatusBarAction() {
  if (statusState === "error") {
    if (outputChannel) {
      outputChannel.show(true);
    }
    const choice = await vscode.window.showErrorMessage(
      "Zest Language Server is not running.",
      "Restart Language Server"
    );
    if (choice === "Restart Language Server") {
      await restartClient();
    }
    return;
  }

  if (statusState === "disabled") {
    if (outputChannel) {
      outputChannel.show(true);
    }
    vscode.window.showInformationMessage(
      "Zest Language Server is disabled via 'zest.lsp.enable'."
    );
    return;
  }

  await restartClient();
}

/**
 * Inspects the active editor to see if the cursor sits on a `zest.*` diagnostic code.
 */
function getDiagnosticCodeAtCursor() {
  const editor = vscode.window.activeTextEditor;
  if (!editor || !editor.document || !editor.selection) return "";
  if (typeof editor.document.getWordRangeAtPosition !== "function") return "";
  const range = editor.document.getWordRangeAtPosition(
    editor.selection.active,
    /zest\.[a-zA-Z0-9_.-]+/
  );
  return range ? editor.document.getText(range) : "";
}

/**
 * Runs `zest explain <code>` (or `zest explain --list` when blank) in the OutputChannel.
 */
async function explainDiagnosticCode() {
  const defaultCode = getDiagnosticCodeAtCursor();
  const code = await vscode.window.showInputBox({
    prompt: "Enter a Zest diagnostic code (e.g. zest.core.leak or leak) or leave blank for --list",
    placeHolder: "zest.core.leak",
    value: defaultCode || undefined,
  });
  if (code === undefined) return;

  const trimmed = code.trim();
  const args = trimmed.length > 0 ? ["explain", trimmed] : ["explain", "--list"];
  await runZestCommand(args, { title: "Zest: Explaining diagnostic code..." });
}

/**
 * Resolves workspace CLI arguments when no `.zest` file is active: prefers `build.zest`
 * or `build.zig` (`buildArgs`), then probes `src/main.zest` / `src/root.zest` with
 * `fileSubcommand`, returning `null` if no valid Zest entrypoint exists.
 */
function resolveWorkspaceArgs(workspaceRoot, buildArgs, fileSubcommand) {
  if (
    fs.existsSync(path.join(workspaceRoot, "build.zest")) ||
    fs.existsSync(path.join(workspaceRoot, "build.zig"))
  ) {
    return buildArgs;
  }
  for (const candidate of [path.join("src", "main.zest"), path.join("src", "root.zest")]) {
    const fullPath = path.join(workspaceRoot, candidate);
    if (fs.existsSync(fullPath)) {
      return [fileSubcommand, fullPath];
    }
  }
  return null;
}

/**
 * Runs `zest check` on the active saved `.zest`/`.zig` source file or the resolved
 * workspace root. `.zon` files (which share the `"zig"` language ID) skip single-file
 * invocation and fall through to workspace fallback using the active document's URI
 * so multi-root workspaces and standalone `build.zig.zon` folders pick the right project.
 */
async function runCheck() {
  const editor = vscode.window.activeTextEditor;
  const activeUri = editor && editor.document ? editor.document.uri : undefined;
  if (
    editor &&
    editor.document &&
    isZestOrZigLanguage(editor.document.languageId) &&
    !isZonDocument(editor.document)
  ) {
    if (activeUri.scheme !== "file") {
      vscode.window.showWarningMessage("Save the .zest/.zig file before running 'zest check'.");
      return;
    }
    const fsPath = activeUri.fsPath;
    const res = await runZestCommand(["check", fsPath], {
      title: `Zest: Checking ${path.basename(fsPath)}...`,
      fileUri: activeUri,
    });
    if (res.ok) {
      vscode.window.showInformationMessage(`Zest check passed: ${path.basename(fsPath)}`);
    }
    return;
  }

  const workspaceRoot = resolveWorkspaceRoot(activeUri);
  if (!workspaceRoot) {
    vscode.window.showWarningMessage("Open a .zest/.zig file or workspace folder to run 'zest check'.");
    return;
  }

  const args = resolveWorkspaceArgs(workspaceRoot, ["build"], "check");
  if (!args) {
    vscode.window.showWarningMessage(
      "Open a .zest/.zig file (or a workspace with build.zest or build.zig) to run 'zest check'."
    );
    return;
  }

  const res = await runZestCommand(args, {
    title: "Zest: Checking workspace...",
    cwd: workspaceRoot,
  });
  if (res.ok) {
    vscode.window.showInformationMessage("Zest workspace check passed.");
  }
}

/**
 * Runs `zest test` on the active saved `.zest`/`.zig` source file, or workspace tests
 * (`zest build test` when `build.zig` exists, else `src/main.zest` / `src/root.zest`).
 * `.zon` files skip single-file invocation and pass their URI to `resolveWorkspaceRoot`
 * so multi-root workspaces and standalone `build.zig.zon` folders resolve accurately.
 */
async function runTests() {
  const editor = vscode.window.activeTextEditor;
  const activeUri = editor && editor.document ? editor.document.uri : undefined;
  if (
    editor &&
    editor.document &&
    isZestOrZigLanguage(editor.document.languageId) &&
    !isZonDocument(editor.document)
  ) {
    if (activeUri.scheme !== "file") {
      vscode.window.showWarningMessage("Save the .zest/.zig file before running 'zest test'.");
      return;
    }
    const fsPath = activeUri.fsPath;
    const res = await runZestCommand(["test", fsPath], {
      title: `Zest: Testing ${path.basename(fsPath)}...`,
      fileUri: activeUri,
    });
    if (res.ok) {
      vscode.window.showInformationMessage(`Zest tests passed: ${path.basename(fsPath)}`);
    }
    return;
  }

  const workspaceRoot = resolveWorkspaceRoot(activeUri);
  if (!workspaceRoot) {
    vscode.window.showWarningMessage("Open a .zest/.zig file or workspace folder to run Zest tests.");
    return;
  }

  const args = resolveWorkspaceArgs(workspaceRoot, ["build", "test"], "test");
  if (!args) {
    vscode.window.showWarningMessage(
      "Open a .zest/.zig file (or a workspace with build.zest, build.zig, or src/main.zest) to run Zest tests."
    );
    return;
  }

  const res = await runZestCommand(args, {
    title: "Zest: Running tests...",
    cwd: workspaceRoot,
  });
  if (res.ok) {
    vscode.window.showInformationMessage("Zest tests passed.");
  }
}

/**
 * Runs `zest doc` with optional query/flags (or current saved `.zest`/`.zig` file / workspace by default).
 * Uses `splitArgs` so quoted flags are tokenized safely without spawning a shell.
 * For `.zon` files, blank input runs workspace-level `zest doc` while still passing `fileUri`
 * so `cwd` resolves to the `.zon` file's project directory.
 */
async function runDoc() {
  const input = await vscode.window.showInputBox({
    prompt:
      "Optional `zest doc` query or flags (e.g. std.zest.SlotMap, --emit-md, --emit-html), or leave blank for current file/workspace",
    placeHolder: "std.zest.SlotMap",
  });
  if (input === undefined) return;

  const trimmed = input.trim();
  const editor = vscode.window.activeTextEditor;
  const activeUri = editor && editor.document ? editor.document.uri : undefined;
  const hasSavedDoc =
    editor &&
    editor.document &&
    isZestOrZigLanguage(editor.document.languageId) &&
    activeUri &&
    activeUri.scheme === "file";
  const hasSavedSource = hasSavedDoc && !isZonDocument(editor.document);

  let args;
  if (trimmed.length > 0) {
    try {
      args = ["doc", ...splitArgs(trimmed)];
    } catch (err) {
      vscode.window.showErrorMessage(`Invalid 'zest doc' arguments: ${err.message}`);
      return;
    }
  } else if (hasSavedSource) {
    args = ["doc", activeUri.fsPath];
  } else {
    args = ["doc"];
  }

  const res = await runZestCommand(args, {
    title: "Zest: Running zest doc...",
    fileUri: hasSavedDoc ? activeUri : undefined,
  });
  if (res.ok) {
    vscode.window.showInformationMessage("Zest documentation command completed.");
  }
}

/**
 * Toggles Core `.zest` ownership inlay hints via VS Code's language-scoped
 * `[zest]` `editor.inlayHints.enabled` setting so open editors refresh immediately.
 * Kept scoped to `[zest]` because ownership hints are a Core `.zest` concept, avoiding
 * unintended changes to unrelated `[zig]` inlay hint preferences.
 * Treats legacy boolean `false` as disabled and falls back to Global settings if
 * updating Workspace settings fails (e.g. read-only or virtual workspaces).
 */
async function toggleInlayHints() {
  const editorConfig = vscode.workspace.getConfiguration("editor", { languageId: "zest" });
  const current = editorConfig.get("inlayHints.enabled", "on");
  const currentlyEnabled =
    current !== false && current !== "off" && current !== "offUnlessPressed";
  const nextValue = currentlyEnabled ? "off" : "on";

  const hasWorkspace =
    Array.isArray(vscode.workspace.workspaceFolders) &&
    vscode.workspace.workspaceFolders.length > 0;
  const target = hasWorkspace
    ? vscode.ConfigurationTarget.Workspace
    : vscode.ConfigurationTarget.Global;

  try {
    await editorConfig.update("inlayHints.enabled", nextValue, target, true);
  } catch (err) {
    if (target === vscode.ConfigurationTarget.Workspace) {
      if (outputChannel) {
        outputChannel.appendLine(
          `Workspace inlay hint setting update failed (${err && err.message ? err.message : String(err)}); falling back to Global settings.`
        );
      }
      await editorConfig.update(
        "inlayHints.enabled",
        nextValue,
        vscode.ConfigurationTarget.Global,
        true
      );
    } else {
      throw err;
    }
  }

  vscode.window.showInformationMessage(
    nextValue === "on"
      ? "Zest ownership inlay hints enabled."
      : "Zest ownership inlay hints disabled."
  );
}

/**
 * Unescapes a Zig/Zest double-quoted string literal body without throwing on
 * partial or malformed escape sequences encountered while editing live buffers.
 */
function unescapeZigString(raw) {
  let out = "";
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (ch !== "\\" || i + 1 >= raw.length) {
      out += ch;
      continue;
    }
    const next = raw[i + 1];
    switch (next) {
      case '"':
      case "'":
      case "\\":
        out += next;
        i += 1;
        break;
      case "n":
        out += "\n";
        i += 1;
        break;
      case "r":
        out += "\r";
        i += 1;
        break;
      case "t":
        out += "\t";
        i += 1;
        break;
      case "x":
        if (i + 3 < raw.length && /^[0-9a-fA-F]{2}$/.test(raw.slice(i + 2, i + 4))) {
          out += String.fromCharCode(parseInt(raw.slice(i + 2, i + 4), 16));
          i += 3;
        } else {
          out += next;
          i += 1;
        }
        break;
      case "u":
        if (raw[i + 2] === "{") {
          const closeBrace = raw.indexOf("}", i + 3);
          const hex = closeBrace > i + 3 ? raw.slice(i + 3, closeBrace) : "";
          if (/^[0-9a-fA-F]+$/.test(hex)) {
            const cp = parseInt(hex, 16);
            if (cp >= 0 && cp <= 0x10ffff) {
              out += String.fromCodePoint(cp);
              i = closeBrace;
              break;
            }
          }
        }
        out += next;
        i += 1;
        break;
      default:
        out += next;
        i += 1;
        break;
    }
  }
  return out;
}

/**
 * Checks whether the next non-blank, non-comment line after `lineIdx` starts with `{`.
 * Allows discovering `test "name"\n{` declarations without losing brace-depth accuracy.
 */
function nextNonEmptyLineStartsWithBrace(lines, lineIdx) {
  for (let j = lineIdx + 1; j < lines.length; j += 1) {
    const trimmed = lines[j].replace(/\r$/, "").trimStart();
    if (trimmed.length === 0 || trimmed.startsWith("//")) continue;
    return trimmed.startsWith("{");
  }
  return false;
}

/**
 * Attempts to parse a `test` declaration starting at `startCol` on `line`.
 * Recognizes `test "name" {`, `test ident {`, and unnamed `test {`.
 * Returns `{ test, braceCol }` where `braceCol` is the column of `{` on the same
 * line (or `-1` when `{` sits on the next non-comment line), or `null` if not a test.
 */
function parseTestHeader(line, startCol, lineIdx, lines) {
  const afterKeyword = startCol + 4;
  if (afterKeyword < line.length && /[A-Za-z0-9_]/.test(line[afterKeyword])) {
    return null;
  }

  let cursor = afterKeyword;
  while (cursor < line.length && (line[cursor] === " " || line[cursor] === "\t")) {
    cursor += 1;
  }

  // Unnamed test with `{` on the next non-blank/non-comment line: `test\n{`
  if (cursor >= line.length) {
    if (nextNonEmptyLineStartsWithBrace(lines, lineIdx)) {
      const label = `test (line ${lineIdx + 1})`;
      return {
        test: { name: label, label, line: lineIdx, startCol, endCol: afterKeyword, filterName: null },
        braceCol: -1,
      };
    }
    return null;
  }

  // Unnamed test with `{` on the same line: `test {`
  if (line[cursor] === "{") {
    const label = `test (line ${lineIdx + 1})`;
    return {
      test: { name: label, label, line: lineIdx, startCol, endCol: afterKeyword, filterName: null },
      braceCol: cursor,
    };
  }

  // String-named test: `test "some name" {`
  if (line[cursor] === '"') {
    const contentStart = cursor + 1;
    let p = contentStart;
    let closed = false;
    while (p < line.length) {
      if (line[p] === "\\") {
        p += 2;
        continue;
      }
      if (line[p] === '"') {
        closed = true;
        break;
      }
      p += 1;
    }
    if (!closed) return null;

    const rawName = line.slice(contentStart, p);
    const name = unescapeZigString(rawName);
    const endCol = p + 1;
    // Empty `test ""` cannot be targeted by `--test-filter ""` (which matches everything);
    // give it a clear synthetic label and leave `filterName` null so it runs as a file test.
    const testInfo =
      name.length === 0
        ? {
            name: `test "" (line ${lineIdx + 1})`,
            label: `test "" (line ${lineIdx + 1})`,
            line: lineIdx,
            startCol,
            endCol,
            filterName: null,
          }
        : { name, label: name, line: lineIdx, startCol, endCol, filterName: name };

    let after = endCol;
    while (after < line.length && (line[after] === " " || line[after] === "\t")) {
      after += 1;
    }
    if (line[after] === "{") {
      return { test: testInfo, braceCol: after };
    }
    const rest = line.slice(after);
    if ((rest.length === 0 || rest.startsWith("//")) && nextNonEmptyLineStartsWithBrace(lines, lineIdx)) {
      return { test: testInfo, braceCol: -1 };
    }
    return null;
  }

  // Identifier-named test: `test Foo {`
  if (/[A-Za-z_]/.test(line[cursor])) {
    const identStart = cursor;
    let p = identStart + 1;
    while (p < line.length && /[A-Za-z0-9_]/.test(line[p])) {
      p += 1;
    }
    const ident = line.slice(identStart, p);
    let after = p;
    while (after < line.length && (line[after] === " " || line[after] === "\t")) {
      after += 1;
    }
    if (line[after] === "{") {
      return {
        test: { name: ident, label: ident, line: lineIdx, startCol, endCol: p, filterName: ident },
        braceCol: after,
      };
    }
    const rest = line.slice(after);
    if ((rest.length === 0 || rest.startsWith("//")) && nextNonEmptyLineStartsWithBrace(lines, lineIdx)) {
      return {
        test: { name: ident, label: ident, line: lineIdx, startCol, endCol: p, filterName: ident },
        braceCol: -1,
      };
    }
    return null;
  }

  return null;
}

/**
 * Discovers top-level Zest/Zig `test` declarations in source text in a single O(N) pass.
 * Tracks brace depth while skipping `//` comments, `\\` multiline strings, `"..."`
 * string literals, and `'...'` char literals so commented-out or embedded `test`
 * snippets never produce false positives.
 */
function discoverTestsInSource(text) {
  if (typeof text !== "string" || text.length === 0) return [];

  const lines = text.split("\n");
  const tests = [];
  let braceDepth = 0;

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx += 1) {
    const line = lines[lineIdx].endsWith("\r") ? lines[lineIdx].slice(0, -1) : lines[lineIdx];
    let atStmtBoundary = true;

    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];

      if (ch === " " || ch === "\t") {
        continue;
      }

      // Line comments (`//`, `///`, `//!`) and multiline strings (`\\`) run to end of line.
      if (ch === "/" && line[i + 1] === "/") {
        break;
      }
      if (ch === "\\" && line[i + 1] === "\\") {
        break;
      }

      // Skip double-quoted string literal while respecting backslash escapes.
      if (ch === '"') {
        i += 1;
        while (i < line.length) {
          if (line[i] === "\\") {
            i += 2;
            continue;
          }
          if (line[i] === '"') break;
          i += 1;
        }
        atStmtBoundary = false;
        continue;
      }

      // Skip single-quoted character literal so `'{'`, `'}'`, or `'"'` never skew state.
      if (ch === "'") {
        i += 1;
        while (i < line.length) {
          if (line[i] === "\\") {
            i += 2;
            continue;
          }
          if (line[i] === "'") break;
          i += 1;
        }
        atStmtBoundary = false;
        continue;
      }

      if (ch === "{") {
        braceDepth += 1;
        atStmtBoundary = true;
        continue;
      }
      if (ch === "}") {
        if (braceDepth > 0) braceDepth -= 1;
        atStmtBoundary = true;
        continue;
      }
      if (ch === ";") {
        atStmtBoundary = true;
        continue;
      }

      if (braceDepth === 0 && atStmtBoundary && ch === "t" && line.startsWith("test", i)) {
        const parsed = parseTestHeader(line, i, lineIdx, lines);
        if (parsed) {
          tests.push(parsed.test);
          if (parsed.braceCol >= 0) {
            braceDepth += 1;
            i = parsed.braceCol;
            atStmtBoundary = true;
            continue;
          }
          // Brace is on a following line; skip remainder of this line (at most a comment).
          break;
        }
      }

      // Track statement boundaries when `test` appears after `test\n{` etc.
      atStmtBoundary = false;
    }
  }

  return tests;
}

/**
 * Walks upward from `startDir` looking for the nearest directory containing `build.zig`.
 * Used to fall back to `zest build test` when a standalone `zest test <file>` fails
 * because the file imports a package module declared in `build.zig`.
 */
function findNearestBuildZig(startDir) {
  if (typeof startDir !== "string" || startDir.length === 0) return null;
  let dir = path.resolve(startDir);
  for (;;) {
    if (fs.existsSync(path.join(dir, "build.zig"))) {
      return dir;
    }
    const parent = path.dirname(dir);
    if (parent === dir) return null;
    dir = parent;
  }
}

/**
 * Converts newlines to `\r\n` without doubling existing `\r\n` pairs, as required
 * by VS Code's `TestRun.appendOutput` terminal panel.
 */
function toTerminalText(text) {
  if (!text) return "";
  return text.replace(/\r\n/g, "\n").replace(/\r/g, "\n").replace(/\n/g, "\r\n");
}

/**
 * Parses `zest test` / `zest build test` output into structured per-test failure
 * entries, skipped test names, and compiler error locations.
 */
function parseTestOutput(output, targetFilePath, baseDir) {
  const failedTests = [];
  const skippedTests = [];
  const compilerErrors = [];
  if (!output) return { failedTests, skippedTests, compilerErrors };

  const resolveLocPath = (rawPath) => {
    const trimmed = rawPath.trim();
    return path.isAbsolute(trimmed)
      ? trimmed
      : path.resolve(baseDir || path.dirname(targetFilePath || "."), trimmed);
  };

  const normalizedTarget = targetFilePath ? path.resolve(targetFilePath) : null;
  const lines = output.replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  let currentFailure = null;

  for (const line of lines) {
    const failMatch = /^\s*\d+\/\d+\s+(.*?)\.\.\.FAIL\s*\(([^)]*)\)\s*$/.exec(line);
    if (failMatch) {
      const rawName = failMatch[1].trim();
      const errorName = failMatch[2].trim();
      currentFailure = {
        rawName,
        errorName,
        message: errorName ? `FAIL (${errorName})` : "FAIL",
        file: null,
        line: null,
        column: null,
        hasPreferredLocation: false,
      };
      failedTests.push(currentFailure);
      continue;
    }

    const skipMatch = /^\s*\d+\/\d+\s+(.*?)\.\.\.SKIP\s*$/.exec(line);
    if (skipMatch) {
      skippedTests.push(skipMatch[1].trim());
      currentFailure = null;
      continue;
    }

    const passMatch = /^\s*\d+\/\d+\s+(.*?)\.\.\.OK\s*$/.exec(line);
    if (passMatch) {
      currentFailure = null;
      continue;
    }

    const errMatch = /^(.+?):(\d+):(\d+):\s*error:\s*(.+)$/.exec(line);
    if (errMatch) {
      compilerErrors.push({
        file: resolveLocPath(errMatch[1]),
        line: parseInt(errMatch[2], 10),
        column: parseInt(errMatch[3], 10),
        message: errMatch[4].trim(),
      });
      continue;
    }

    if (currentFailure) {
      const frameMatch = /^(.+?):(\d+):(\d+):\s*0x[0-9a-fA-F]+\s+in\s/.exec(line);
      if (frameMatch) {
        const frameFile = resolveLocPath(frameMatch[1]);
        const isTargetFile = Boolean(normalizedTarget && frameFile === normalizedTarget);
        if (!currentFailure.file || (!currentFailure.hasPreferredLocation && isTargetFile)) {
          currentFailure.file = frameFile;
          currentFailure.line = parseInt(frameMatch[2], 10);
          currentFailure.column = parseInt(frameMatch[3], 10);
          currentFailure.hasPreferredLocation = isTargetFile;
        }
      }
    }
  }

  return { failedTests, skippedTests, compilerErrors };
}

/**
 * Matches a discovered test name against Zig/Zest test-runner output labels
 * (which may prefix names with `test.`, `decltest.`, or `<module>.test.`).
 * When `targetFilePath` and `entryFile` are both known (e.g. during a whole-project
 * `zest build test` fallback), requires the failure frame to match `targetFilePath`
 * so a same-named test in another file is not misattributed.
 */
function testNameMatchesEntry(itemName, rawEntryName, targetFilePath, entryFile) {
  if (!itemName || !rawEntryName) return false;
  if (
    targetFilePath &&
    entryFile &&
    path.resolve(targetFilePath) !== path.resolve(entryFile)
  ) {
    return false;
  }
  return (
    rawEntryName === itemName ||
    rawEntryName === `test.${itemName}` ||
    rawEntryName === `decltest.${itemName}` ||
    rawEntryName.endsWith(`.test.${itemName}`) ||
    rawEntryName.endsWith(`.decltest.${itemName}`)
  );
}

/**
 * Builds a `vscode.TestMessage` with an optional source location for inline gutter errors.
 */
function createTestMessage(text, loc) {
  const msg =
    typeof vscode.TestMessage === "function"
      ? new vscode.TestMessage(text)
      : { message: text, location: undefined };
  if (
    loc &&
    loc.file &&
    typeof loc.line === "number" &&
    typeof vscode.Location === "function" &&
    typeof vscode.Position === "function" &&
    vscode.Uri &&
    typeof vscode.Uri.file === "function"
  ) {
    msg.location = new vscode.Location(
      vscode.Uri.file(loc.file),
      new vscode.Position(Math.max(0, loc.line - 1), Math.max(0, (loc.column || 1) - 1))
    );
  }
  return msg;
}

/**
 * Returns `true` when `uri` points to a local `.zest` or `.zig` source file (never `.zon`).
 */
function isTestableUri(uri) {
  if (!uri || uri.scheme !== "file" || typeof uri.fsPath !== "string") return false;
  if (isZonDocument({ uri })) return false;
  const ext = path.extname(uri.fsPath).toLowerCase();
  return ext === ".zest" || ext === ".zig";
}

/**
 * Returns `true` when `fsPath` sits inside a build, cache, or VCS directory that
 * should never appear in the Testing sidebar. Evaluates path segments relative to
 * the containing workspace root (matching `WORKSPACE_TEST_EXCLUDE`) so a workspace
 * itself located under e.g. `.tmp/` is not silently ignored.
 */
function isExcludedTestPath(fsPath, uri) {
  if (typeof fsPath !== "string" || fsPath.length === 0) return false;
  const wsRoot = resolveWorkspaceRoot(uri || { scheme: "file", fsPath });
  const normalizedPath = path.normalize(fsPath);
  const normalizedRoot = wsRoot ? path.normalize(wsRoot) : null;
  const pathToCheck =
    normalizedRoot && normalizedPath.startsWith(normalizedRoot + path.sep)
      ? path.relative(normalizedRoot, normalizedPath)
      : normalizedPath;
  const segments = pathToCheck.split(/[\\/]/);
  for (const seg of segments) {
    if (EXCLUDED_DIR_NAMES.has(seg)) return true;
  }
  return false;
}

/**
 * Finds an already-open `.zest`/`.zig` `TextDocument` matching `fsPath`, or `null`.
 * Prevents disk watcher reads from clobbering newer unsaved editor buffers.
 */
function findOpenTextDocument(fsPath) {
  if (!Array.isArray(vscode.workspace.textDocuments)) return null;
  for (const doc of vscode.workspace.textDocuments) {
    if (
      doc &&
      doc.uri &&
      doc.uri.scheme === "file" &&
      doc.uri.fsPath === fsPath &&
      isZestOrZigLanguage(doc.languageId) &&
      typeof doc.getText === "function"
    ) {
      return doc;
    }
  }
  return null;
}

/**
 * Advances and returns the per-file sync generation counter so stale async
 * disk reads cannot overwrite newer edits or resurrect deleted test items.
 */
function bumpFileSyncGen(fsPath) {
  const next = (fileSyncGen.get(fsPath) || 0) + 1;
  fileSyncGen.set(fsPath, next);
  return next;
}

/**
 * Returns the deterministic `TestItem.id` used for a file node in the Testing sidebar.
 */
function fileItemIdForPath(fsPath) {
  return `file:${fsPath}`;
}

/**
 * Deletes a file `TestItem` and clears its own and its children's metadata entries.
 */
function removeFileTestItem(uri) {
  if (!testController || !uri || typeof uri.fsPath !== "string") return;
  bumpFileSyncGen(uri.fsPath);
  const id = fileItemIdForPath(uri.fsPath);
  const existing = testController.items.get(id);
  if (existing && existing.children && typeof existing.children.forEach === "function") {
    existing.children.forEach((child) => testItemMeta.delete(child.id));
  }
  testItemMeta.delete(id);
  testController.items.delete(id);
}

/**
 * Synchronizes a document's discovered tests into the VS Code TestController hierarchy.
 * Removes the file item when no tests remain so the Testing sidebar stays uncluttered.
 */
function syncDocumentTests(uri, text) {
  if (!testController || isDeactivating || !isTestableUri(uri)) return;
  const fsPath = uri.fsPath;
  if (isExcludedTestPath(fsPath, uri)) return;
  bumpFileSyncGen(fsPath);
  const tests = discoverTestsInSource(text);

  if (tests.length === 0) {
    removeFileTestItem(uri);
    return;
  }

  const fileId = fileItemIdForPath(fsPath);
  let fileItem = testController.items.get(fileId);
  if (!fileItem) {
    const wsRoot = resolveWorkspaceRoot(uri);
    const label =
      wsRoot && fsPath.startsWith(wsRoot + path.sep)
        ? path.relative(wsRoot, fsPath)
        : path.basename(fsPath);
    fileItem = testController.createTestItem(fileId, label, uri);
    testController.items.add(fileItem);
  }
  fileItem.canResolveChildren = false;
  testItemMeta.set(fileId, { kind: "file", filePath: fsPath });

  if (fileItem.children && typeof fileItem.children.forEach === "function") {
    fileItem.children.forEach((oldChild) => testItemMeta.delete(oldChild.id));
  }

  const children = [];
  for (let i = 0; i < tests.length; i += 1) {
    const t = tests[i];
    const childId = `${fsPath}::${t.line}:${t.startCol}:${t.label}:${i}`;
    const child = testController.createTestItem(childId, t.label, uri);
    if (typeof vscode.Range === "function") {
      child.range = new vscode.Range(t.line, t.startCol, t.line, t.endCol);
    }
    testItemMeta.set(childId, {
      kind: "test",
      filePath: fsPath,
      name: t.name,
      label: t.label,
      filterName: t.filterName,
      line: t.line,
    });
    children.push(child);
  }
  fileItem.children.replace(children);
}

/**
 * Reads a closed `.zest`/`.zig` file from disk and syncs its discovered tests into
 * the controller. Skips excluded directories, defers to open editor buffers so unsaved
 * edits are never clobbered, and uses a generation counter to drop stale reads.
 */
async function syncUriFromDisk(uri, options = {}) {
  if (!testController || isDeactivating || !isTestableUri(uri)) return;
  const fsPath = uri.fsPath;
  if (isExcludedTestPath(fsPath, uri)) return;

  if (!options.ignoreOpenDoc) {
    const openDoc = findOpenTextDocument(fsPath);
    if (openDoc) {
      syncDocumentTests(openDoc.uri, openDoc.getText());
      return;
    }
  }

  const gen = bumpFileSyncGen(fsPath);
  try {
    const content = await fs.promises.readFile(fsPath, "utf8");
    if (!testController || isDeactivating || fileSyncGen.get(fsPath) !== gen) return;
    if (!options.ignoreOpenDoc && findOpenTextDocument(fsPath)) return;
    syncDocumentTests(uri, content);
  } catch (err) {
    if (err && err.code === "ENOENT" && fileSyncGen.get(fsPath) === gen) {
      removeFileTestItem(uri);
    }
  }
}

/**
 * Scans workspace `.zest` and `.zig` files (excluding build/cache directories),
 * populates the TestController preferring open document buffers over disk contents,
 * and prunes stale file items that no longer exist in the workspace or open editors.
 */
async function discoverWorkspaceTests() {
  if (!testController || isDeactivating) return;
  if (!vscode.workspace || typeof vscode.workspace.findFiles !== "function") return;

  const openDocs = new Map();
  if (Array.isArray(vscode.workspace.textDocuments)) {
    for (const doc of vscode.workspace.textDocuments) {
      if (doc && doc.uri && doc.uri.scheme === "file" && typeof doc.getText === "function") {
        openDocs.set(doc.uri.fsPath, doc);
      }
    }
  }

  const seenFileIds = new Set();
  const uris = await vscode.workspace.findFiles(WORKSPACE_TEST_GLOB, WORKSPACE_TEST_EXCLUDE);
  for (const uri of uris) {
    if (!testController || isDeactivating) return;
    if (!isTestableUri(uri) || isExcludedTestPath(uri.fsPath, uri)) continue;
    seenFileIds.add(fileItemIdForPath(uri.fsPath));
    const openDoc = openDocs.get(uri.fsPath);
    if (openDoc && isZestOrZigLanguage(openDoc.languageId)) {
      syncDocumentTests(uri, openDoc.getText());
    } else {
      await syncUriFromDisk(uri);
    }
  }

  if (!testController || isDeactivating) return;
  const staleUris = [];
  testController.items.forEach((item) => {
    const meta = testItemMeta.get(item.id);
    if (!meta || meta.kind !== "file") return;
    if (!seenFileIds.has(item.id) && !openDocs.has(meta.filePath)) {
      staleUris.push(item.uri);
    }
  });
  for (const uri of staleUris) {
    removeFileTestItem(uri);
  }
}

/**
 * Converts a `vscode.TestRunRequest` into a deduplicated list of runnable tasks
 * (either individual `--test-filter` test cases or whole-file runs) while honoring
 * `request.exclude` in both parent-and-child directions.
 */
function buildTestRunTasks(controller, request) {
  const excludedIds = new Set();
  if (request && request.exclude) {
    for (const item of request.exclude) {
      if (item && item.id) excludedIds.add(item.id);
    }
  }

  const rawInclude = [];
  if (request && request.include && request.include.length > 0) {
    for (const item of request.include) {
      rawInclude.push(item);
    }
  } else {
    controller.items.forEach((fileItem) => {
      rawInclude.push(fileItem);
    });
  }

  const coveredFiles = new Set();
  const tasks = [];

  // First pass: register whole-file inclusions so duplicate child selections collapse.
  // If any child in a file is explicitly excluded and remaining children have filterable
  // names, expand to per-test tasks so excluded tests truly do not execute.
  for (const item of rawInclude) {
    if (!item || excludedIds.has(item.id)) continue;
    const meta = testItemMeta.get(item.id);
    if (!meta || meta.kind !== "file") continue;
    if (coveredFiles.has(meta.filePath)) continue;
    coveredFiles.add(meta.filePath);

    const includedChildren = [];
    let hasExcludedChild = false;
    if (item.children && typeof item.children.forEach === "function") {
      item.children.forEach((child) => {
        if (excludedIds.has(child.id)) {
          hasExcludedChild = true;
        } else {
          includedChildren.push(child);
        }
      });
    }

    if (includedChildren.length === 0 && hasExcludedChild) {
      continue;
    }

    const allFilterable =
      includedChildren.length > 0 &&
      includedChildren.every((c) => {
        const cm = testItemMeta.get(c.id);
        return Boolean(cm && cm.filterName !== null);
      });

    if (hasExcludedChild && allFilterable) {
      for (const child of includedChildren) {
        const cm = testItemMeta.get(child.id);
        tasks.push({
          kind: "single",
          fileItem: item,
          testItem: child,
          meta: cm,
          filePath: cm.filePath,
          filterName: cm.filterName,
        });
      }
      continue;
    }

    tasks.push({
      kind: "file",
      fileItem: item,
      childItems: includedChildren,
      filePath: meta.filePath,
    });
  }

  // Second pass: add individual test items not already covered (or excluded) by their parent file.
  for (const item of rawInclude) {
    if (!item || excludedIds.has(item.id)) continue;
    const meta = testItemMeta.get(item.id);
    if (!meta || meta.kind !== "test") continue;
    const parentId = fileItemIdForPath(meta.filePath);
    if (coveredFiles.has(meta.filePath) || excludedIds.has(parentId)) continue;
    const fileItem = controller.items.get(parentId);
    tasks.push({
      kind: "single",
      fileItem,
      testItem: item,
      meta,
      filePath: meta.filePath,
      filterName: meta.filterName,
    });
  }

  return tasks;
}

/**
 * Executes a single test task (with automatic `zest build test` fallback when a
 * standalone `zest test` cannot resolve a `build.zig` module) and updates `run`.
 */
async function executeTestTask(run, task, token) {
  const activeItems = task.kind === "file" ? [task.fileItem, ...task.childItems] : [task.testItem];
  for (const item of activeItems) {
    if (item) run.started(item);
  }

  const markSkipped = () => {
    if (typeof run.skipped !== "function") return;
    for (const item of activeItems) {
      if (item) run.skipped(item);
    }
  };

  if (token && token.isCancellationRequested) {
    markSkipped();
    return { cancelled: true };
  }

  const command = getZestPath();
  const args =
    task.kind === "single" && task.filterName !== null
      ? ["test", task.filePath, "--test-filter", task.filterName]
      : ["test", task.filePath];
  let cwd =
    (task.fileItem && resolveWorkspaceRoot(task.fileItem.uri)) || path.dirname(task.filePath);
  let usedBuildFallback = false;

  const startedAt = Date.now();
  run.appendOutput(toTerminalText(`> ${command} ${args.join(" ")}\n`));

  let res = await runZestCommand(args, {
    cwd,
    showProgress: false,
    logToOutputChannel: false,
    cancellationToken: token,
  });

  if (res.stdout) run.appendOutput(toTerminalText(res.stdout));
  if (res.stderr) run.appendOutput(toTerminalText(res.stderr));

  if (res.cancelled || (token && token.isCancellationRequested)) {
    markSkipped();
    return { cancelled: true };
  }

  // In `zest init --zest` projects, source files import packages defined in `build.zig`,
  // which standalone `zest test <file>` does not know about; fall back transparently.
  if (!res.ok && MODULE_NOT_FOUND_RE.test(res.stderr || "")) {
    const buildDir = findNearestBuildZig(path.dirname(task.filePath));
    if (buildDir) {
      if (token && token.isCancellationRequested) {
        markSkipped();
        return { cancelled: true };
      }
      run.appendOutput(
        toTerminalText(
          `\n[zest] Detected build.zig module import; retrying with 'zest build test' in ${buildDir}...\n`
        )
      );
      cwd = buildDir;
      usedBuildFallback = true;
      res = await runZestCommand(["build", "test"], {
        cwd: buildDir,
        showProgress: false,
        logToOutputChannel: false,
        cancellationToken: token,
      });
      if (res.stdout) run.appendOutput(toTerminalText(res.stdout));
      if (res.stderr) run.appendOutput(toTerminalText(res.stderr));

      if (res.cancelled || (token && token.isCancellationRequested)) {
        markSkipped();
        return { cancelled: true };
      }
    }
  }

  const duration = Date.now() - startedAt;
  const combined = `${res.stdout || ""}\n${res.stderr || ""}`;
  const parsed = parseTestOutput(combined, task.filePath, cwd);
  const matchTargetFile = usedBuildFallback ? task.filePath : null;

  if (res.ok) {
    if (task.kind === "single") {
      const skipped = parsed.skippedTests.some((s) =>
        testNameMatchesEntry(task.meta.name, s, null, null)
      );
      if (skipped && typeof run.skipped === "function") {
        run.skipped(task.testItem);
      } else {
        run.passed(task.testItem, duration);
      }
    } else {
      for (const child of task.childItems) {
        const meta = testItemMeta.get(child.id);
        const skipped =
          meta && parsed.skippedTests.some((s) => testNameMatchesEntry(meta.name, s, null, null));
        if (skipped && typeof run.skipped === "function") {
          run.skipped(child);
        } else {
          run.passed(child, duration);
        }
      }
      run.passed(task.fileItem, duration);
    }
    return { cancelled: false };
  }

  const buildFallbackMessage = () => {
    const suffix = usedBuildFallback ? " (from 'zest build test' fallback)" : "";
    if (parsed.compilerErrors.length > 0) {
      const firstErr = parsed.compilerErrors[0];
      return createTestMessage(`${firstErr.message}${suffix}`, firstErr);
    }
    if (parsed.failedTests.length > 0) {
      const firstFail = parsed.failedTests[0];
      return createTestMessage(`${firstFail.message}${suffix}`, firstFail);
    }
    const rawDetail = (
      res.stderr ||
      res.stdout ||
      (res.err && res.err.message) ||
      "Test run failed."
    ).trim();
    return createTestMessage(`${rawDetail}${suffix}`, null);
  };

  if (task.kind === "single") {
    const matched = parsed.failedTests.find((f) =>
      testNameMatchesEntry(task.meta.name, f.rawName, matchTargetFile, f.file)
    );
    const sameFileFail =
      !usedBuildFallback && parsed.failedTests.length > 0
        ? parsed.failedTests[0]
        : parsed.failedTests.find(
            (f) => f.file && path.resolve(f.file) === path.resolve(task.filePath)
          );
    const msg = matched
      ? createTestMessage(matched.message, matched)
      : sameFileFail
        ? createTestMessage(
            task.filterName === null
              ? `${sameFileFail.message} (from whole-file run for unnamed test)`
              : sameFileFail.message,
            sameFileFail
          )
        : buildFallbackMessage();
    run.failed(task.testItem, msg, duration);
    return { cancelled: false };
  }

  if (parsed.failedTests.length > 0) {
    // Buffer per-child outcomes until we know whether at least one child matched,
    // avoiding conflicting passed->failed double transitions when a failure cannot
    // be mapped to a named child (e.g. unnamed tests or cross-file fallback failures).
    const outcomes = [];
    let matchedAnyChild = false;
    for (const child of task.childItems) {
      const meta = testItemMeta.get(child.id);
      const matched =
        meta &&
        parsed.failedTests.find((f) =>
          testNameMatchesEntry(meta.name, f.rawName, matchTargetFile, f.file)
        );
      if (matched) {
        matchedAnyChild = true;
        outcomes.push({ child, state: "failed", msg: createTestMessage(matched.message, matched) });
      } else if (
        meta &&
        parsed.skippedTests.some((s) => testNameMatchesEntry(meta.name, s, null, null))
      ) {
        outcomes.push({ child, state: "skipped", msg: null });
      } else {
        outcomes.push({ child, state: "passed", msg: null });
      }
    }

    const firstFail = parsed.failedTests[0];
    const fileMsg = usedBuildFallback && !matchedAnyChild
      ? createTestMessage(`${firstFail.message} (from 'zest build test' fallback)`, firstFail)
      : createTestMessage(firstFail.message, firstFail);

    if (matchedAnyChild) {
      for (const o of outcomes) {
        if (o.state === "failed") {
          run.failed(o.child, o.msg, duration);
        } else if (o.state === "skipped") {
          if (typeof run.skipped === "function") run.skipped(o.child);
        } else {
          run.passed(o.child, duration);
        }
      }
    } else {
      for (const child of task.childItems) {
        run.failed(child, fileMsg, duration);
      }
    }
    run.failed(task.fileItem, fileMsg, duration);
  } else {
    const errMsg = buildFallbackMessage();
    for (const child of task.childItems) {
      run.failed(child, errMsg, duration);
    }
    run.failed(task.fileItem, errMsg, duration);
  }

  return { cancelled: false };
}

/**
 * Returns `true` when `(platform, arch)` is a Tier-1 native `zest dap` target
 * with an in-tree backend (`linux` x64/arm64, `darwin` arm64, `win32` x64).
 */
function isNativeZestDapPlatform(platform, arch) {
  if (platform === "linux" && (arch === "x64" || arch === "arm64")) return true;
  if (platform === "darwin" && arch === "arm64") return true;
  if (platform === "win32" && arch === "x64") return true;
  return false;
}

/**
 * Resolves the native debugger type (`"zest"`, `"lldb"`, or `"cppdbg"`) for **Debug Test**.
 * Honors explicit `zest.debug.type` overrides. When `"auto"`, defaults directly to the
 * built-in `"zest"` DAP server (`zest dap`) on all 4 Tier-1 platforms (Linux x64/arm64,
 * macOS arm64, Windows x64 — zero external extensions needed); on other platforms,
 * falls back to CodeLLDB (`vadimcn.vscode-lldb`) first and then C/C++ (`ms-vscode.cpptools`).
 */
function resolveDebuggerType(platform = process.platform, arch = process.arch) {
  const configured = vscode.workspace.getConfiguration("zest").get("debug.type", "auto");
  if (configured === "zest" || configured === "lldb" || configured === "cppdbg") {
    return configured;
  }

  if (isNativeZestDapPlatform(platform, arch)) {
    return "zest";
  }

  if (vscode.extensions && typeof vscode.extensions.getExtension === "function") {
    if (vscode.extensions.getExtension("vadimcn.vscode-lldb")) {
      return "lldb";
    }
    if (vscode.extensions.getExtension("ms-vscode.cpptools")) {
      return "cppdbg";
    }
  }

  vscode.window.showErrorMessage(
    "No native debugger extension found. Install CodeLLDB (vadimcn.vscode-lldb) or C/C++ (ms-vscode.cpptools) to debug Zest tests."
  );
  return null;
}

const RESERVED_MODULE_NAMES = new Set(["root", "builtin", "std"]);

/**
 * Strips `//` line comments, `\\` multiline string lines, and replaces single-quoted
 * char literal contents with spaces while preserving double-quoted string literals.
 * Keeps `findBuildZigModules` immune to `'"'`, `'{'`, `'}'`, and example snippets
 * embedded inside comments or multiline strings.
 */
function stripLineComments(source) {
  const lines = source.split("\n");
  const out = [];
  for (const line of lines) {
    let inString = false;
    let buf = "";
    for (let i = 0; i < line.length; i += 1) {
      const ch = line[i];
      if (inString) {
        buf += ch;
        if (ch === "\\" && i + 1 < line.length) {
          buf += line[i + 1];
          i += 1;
          continue;
        }
        if (ch === '"') inString = false;
        continue;
      }
      if (ch === '"') {
        inString = true;
        buf += ch;
        continue;
      }
      if (ch === "'") {
        // Blank out char literal so `'"'`, `'/'`, `'{'`, and `'}'` never skew scanning.
        buf += " ";
        i += 1;
        while (i < line.length) {
          const c = line[i];
          if (c === "\\" && i + 1 < line.length) {
            buf += "  ";
            i += 2;
            continue;
          }
          buf += " ";
          if (c === "'") break;
          i += 1;
        }
        continue;
      }
      if (ch === "\\" && line[i + 1] === "\\") {
        break;
      }
      if (ch === "/" && line[i + 1] === "/") {
        break;
      }
      buf += ch;
    }
    out.push(buf);
  }
  return out.join("\n");
}

/**
 * Parses `addModule("<name>", .{ ... .root_source_file = b.path("<rel>") | "<rel>" ... })`
 * declarations from `build.zest` (preferred) or `build.zig` using balanced brace scanning.
 * Only matches `.root_source_file` at brace depth 1 (avoiding nested `.imports` entries),
 * ignores reserved builtin module names (`root`, `builtin`, `std`), and records declared
 * sibling module imports so multi-module debug retries wire `--dep` correctly.
 */
function findBuildZigModules(buildZigDir) {
  if (typeof buildZigDir !== "string" || buildZigDir.length === 0) return [];
  let content = null;
  for (const candidate of ["build.zest", "build.zig"]) {
    try {
      content = fs.readFileSync(path.join(buildZigDir, candidate), "utf8");
      break;
    } catch {
      // Try next candidate.
    }
  }
  if (content === null) return [];

  const stripped = stripLineComments(content);
  const modules = [];
  const seenNames = new Set();
  const addModRe = /\baddModule\s*\(\s*"([^"]+)"\s*,\s*\.?\{/g;
  let match;

  while ((match = addModRe.exec(stripped)) !== null) {
    const modName = match[1];
    if (RESERVED_MODULE_NAMES.has(modName) || seenNames.has(modName)) continue;

    const openBrace = addModRe.lastIndex - 1;
    let depth = 0;
    let closeBrace = -1;
    let inString = false;
    let topLevelText = "";

    for (let i = openBrace; i < stripped.length; i += 1) {
      const ch = stripped[i];
      if (inString) {
        if (depth === 1) topLevelText += ch;
        if (ch === "\\" && i + 1 < stripped.length) {
          if (depth === 1) topLevelText += stripped[i + 1];
          i += 1;
          continue;
        }
        if (ch === '"') inString = false;
        continue;
      }
      if (ch === '"') {
        inString = true;
        if (depth === 1) topLevelText += ch;
        continue;
      }
      if (ch === "{") {
        depth += 1;
        if (depth === 1) continue;
      } else if (ch === "}") {
        depth -= 1;
        if (depth === 0) {
          closeBrace = i;
          break;
        }
      }
      if (depth === 1) {
        topLevelText += ch;
      }
    }

    if (closeBrace < 0) continue;
    const rootMatch = /\.root_source_file\s*=\s*(?:b\.path\s*\(\s*"([^"]+)"\s*\)|"([^"]+)")/.exec(topLevelText);
    if (!rootMatch) continue;

    // Collect any `.name = "<dep>"` references inside the module block for inter-module wiring.
    const fullBlock = stripped.slice(openBrace, closeBrace + 1);
    const deps = [];
    const depRe = /\.name\s*=\s*"([^"]+)"/g;
    let depMatch;
    while ((depMatch = depRe.exec(fullBlock)) !== null) {
      const depName = depMatch[1];
      if (depName !== modName && !RESERVED_MODULE_NAMES.has(depName) && !deps.includes(depName)) {
        deps.push(depName);
      }
    }

    seenNames.add(modName);
    const relPath = rootMatch[1] || rootMatch[2];
    modules.push({
      name: modName,
      relPath,
      absPath: path.resolve(buildZigDir, relPath),
      deps,
    });
  }

  return modules;
}

/**
 * Allocates a unique workspace-local output path under `.zig-cache/zest-debug-tests/`
 * (never `/tmp`) and ensures the parent directory exists.
 */
function createDebugBinaryPath(baseDir) {
  const cacheDir = path.join(baseDir, ".zig-cache", "zest-debug-tests");
  fs.mkdirSync(cacheDir, { recursive: true });
  debugBinaryCounter += 1;
  const ext = process.platform === "win32" ? ".exe" : "";
  return path.join(cacheDir, `test-${process.pid}-${Date.now()}-${debugBinaryCounter}${ext}`);
}

/**
 * Best-effort removal of a compiled debug test binary without masking caller errors.
 */
function removeFileQuietly(filePath) {
  if (!filePath) return;
  try {
    fs.unlinkSync(filePath);
  } catch {
    // Already removed or never emitted.
  }
}

/**
 * Compiles a Zest/Zig test binary without executing it (`--test-no-exec -femit-bin=...`).
 * When standalone compilation fails with a missing `build.zig` module import, parses
 * `addModule(...)` entries from the nearest `build.zig` and retries with `--dep` / `-Mroot` / `-M<mod>`.
 */
async function buildDebugTestBinary(task, binPath, initialCwd, token) {
  const baseArgs = ["test", task.filePath, "--test-no-exec", `-femit-bin=${binPath}`];
  if (task.kind === "single" && task.filterName !== null) {
    baseArgs.push("--test-filter", task.filterName);
  }

  const firstRes = await runZestCommand(baseArgs, {
    cwd: initialCwd,
    showProgress: false,
    logToOutputChannel: false,
    cancellationToken: token,
  });

  if (
    !firstRes.ok &&
    !firstRes.cancelled &&
    !isDeactivating &&
    !(token && token.isCancellationRequested) &&
    MODULE_NOT_FOUND_RE.test(firstRes.stderr || "")
  ) {
    const buildDir = findNearestBuildZig(path.dirname(task.filePath));
    const resolvedTarget = path.resolve(task.filePath);
    // Exclude any module pointing at the target file itself so Zig does not reject
    // the file as belonging to both 'root' and '<mod>'.
    const modules = buildDir
      ? findBuildZigModules(buildDir).filter((m) => path.resolve(m.absPath) !== resolvedTarget)
      : [];
    const availableNames = new Set(modules.map((m) => m.name));
    if (buildDir && modules.length > 0) {
      const retryArgs = ["test", "--test-no-exec", `-femit-bin=${binPath}`];
      if (task.kind === "single" && task.filterName !== null) {
        retryArgs.push("--test-filter", task.filterName);
      }
      for (const mod of modules) {
        retryArgs.push("--dep", mod.name);
      }
      retryArgs.push(`-Mroot=${task.filePath}`);
      for (const mod of modules) {
        if (Array.isArray(mod.deps)) {
          for (const depName of mod.deps) {
            if (availableNames.has(depName)) {
              retryArgs.push("--dep", depName);
            }
          }
        }
        retryArgs.push(`-M${mod.name}=${mod.absPath}`);
      }

      const retryRes = await runZestCommand(retryArgs, {
        cwd: buildDir,
        showProgress: false,
        logToOutputChannel: false,
        cancellationToken: token,
      });
      return {
        res: retryRes,
        args: retryArgs,
        firstArgs: baseArgs,
        firstRes,
        cwd: buildDir,
        retried: true,
      };
    }
  }

  return {
    res: firstRes,
    args: baseArgs,
    firstArgs: null,
    firstRes: null,
    cwd: initialCwd,
    retried: false,
  };
}

/**
 * Compiles the selected Zest/Zig test binary into workspace `.zig-cache/zest-debug-tests/`
 * and launches a native debugger session (`lldb` or `cppdbg`). Cleans up the emitted
 * binary on compile failure, failed launch, debug termination, or extension deactivation.
 */
async function debugTestRequest(controller, request, token) {
  const run = controller.createTestRun(request);
  try {
    const tasks = buildTestRunTasks(controller, request);
    if (tasks.length === 0) return;

    const task = tasks[0];
    const activeItems = task.kind === "file" ? [task.fileItem, ...task.childItems] : [task.testItem];
    const markSkipped = () => {
      if (typeof run.skipped !== "function") return;
      for (const item of activeItems) {
        if (item) run.skipped(item);
      }
    };
    const markFailed = (msg) => {
      for (const item of activeItems) {
        if (item) run.failed(item, msg);
      }
    };

    for (const item of activeItems) {
      if (item) run.started(item);
    }

    if (tasks.length > 1 && typeof run.skipped === "function") {
      for (let i = 1; i < tasks.length; i += 1) {
        const extra = tasks[i];
        const extraItems = extra.kind === "file" ? [extra.fileItem, ...extra.childItems] : [extra.testItem];
        for (const item of extraItems) {
          if (item) run.skipped(item);
        }
      }
    }

    if (token && token.isCancellationRequested) {
      markSkipped();
      return;
    }

    const debuggerType = resolveDebuggerType();
    if (!debuggerType) {
      markFailed(
        createTestMessage(
          "No native debugger extension found. Install CodeLLDB (vadimcn.vscode-lldb) or C/C++ (ms-vscode.cpptools) to debug Zest tests.",
          null
        )
      );
      return;
    }

    if (!vscode.debug || typeof vscode.debug.startDebugging !== "function") {
      markFailed(createTestMessage("VS Code debugging API is unavailable in this host.", null));
      return;
    }

    const baseDir =
      (task.fileItem && resolveWorkspaceRoot(task.fileItem.uri)) || path.dirname(task.filePath);
    let binPath;
    try {
      binPath = createDebugBinaryPath(baseDir);
    } catch (err) {
      const detail = err && err.message ? err.message : String(err);
      markFailed(createTestMessage(`Failed to create debug output directory: ${detail}`, null));
      return;
    }
    const command = getZestPath();
    const startedAt = Date.now();

    const build = await buildDebugTestBinary(task, binPath, baseDir, token);
    if (build.retried && build.firstArgs) {
      run.appendOutput(toTerminalText(`> ${command} ${build.firstArgs.join(" ")}\n`));
      if (build.firstRes.stdout) run.appendOutput(toTerminalText(build.firstRes.stdout));
      if (build.firstRes.stderr) run.appendOutput(toTerminalText(build.firstRes.stderr));
      run.appendOutput(
        toTerminalText(
          `\n[zest] Detected build.zig module import; retrying debug build with module flags in ${build.cwd}...\n`
        )
      );
    }
    run.appendOutput(toTerminalText(`> ${command} ${build.args.join(" ")}\n`));
    if (build.res.stdout) run.appendOutput(toTerminalText(build.res.stdout));
    if (build.res.stderr) run.appendOutput(toTerminalText(build.res.stderr));

    if (build.res.cancelled || isDeactivating || (token && token.isCancellationRequested)) {
      removeFileQuietly(binPath);
      markSkipped();
      return;
    }

    if (!build.res.ok) {
      removeFileQuietly(binPath);
      const combined = `${build.res.stdout || ""}\n${build.res.stderr || ""}`;
      const parsed = parseTestOutput(combined, task.filePath, build.cwd);
      let msg;
      if (parsed.compilerErrors.length > 0) {
        const firstErr = parsed.compilerErrors[0];
        msg = createTestMessage(firstErr.message, firstErr);
      } else {
        const detail = (
          build.res.stderr ||
          build.res.stdout ||
          (build.res.err && build.res.err.message) ||
          "Failed to compile debug test binary."
        ).trim();
        msg = createTestMessage(detail, null);
      }
      const duration = Date.now() - startedAt;
      for (const item of activeItems) {
        if (item) run.failed(item, msg, duration);
      }
      return;
    }

    const label = task.kind === "single" ? task.meta.label : path.basename(task.filePath);
    const debugConfig =
      debuggerType === "zest"
        ? {
            type: "zest",
            request: "launch",
            name: `Debug Zest Test: ${label}`,
            program: binPath,
            cwd: build.cwd,
            args: [],
          }
        : debuggerType === "lldb"
          ? {
              type: "lldb",
              request: "launch",
              name: `Debug Zest Test: ${label}`,
              program: binPath,
              cwd: build.cwd,
              args: [],
            }
          : {
              type: "cppdbg",
              request: "launch",
              name: `Debug Zest Test: ${label}`,
              program: binPath,
              cwd: build.cwd,
              args: [],
              MIMode: process.platform === "darwin" ? "lldb" : "gdb",
            };

    const workspaceFolder =
      typeof vscode.workspace.getWorkspaceFolder === "function" &&
      task.fileItem &&
      task.fileItem.uri
        ? vscode.workspace.getWorkspaceFolder(task.fileItem.uri)
        : undefined;

    if (isDeactivating || (token && token.isCancellationRequested)) {
      removeFileQuietly(binPath);
      markSkipped();
      return;
    }

    activeDebugBinaries.add(binPath);
    try {
      const launched = await vscode.debug.startDebugging(workspaceFolder, debugConfig);
      if (!launched) {
        activeDebugBinaries.delete(binPath);
        removeFileQuietly(binPath);
        markFailed(createTestMessage("Failed to start debug session.", null));
      }
    } catch (err) {
      activeDebugBinaries.delete(binPath);
      removeFileQuietly(binPath);
      const detail = err && err.message ? err.message : String(err);
      markFailed(createTestMessage(`Failed to start debug session: ${detail}`, null));
    }
  } finally {
    run.end();
  }
}

/**
 * Initializes VS Code's native Testing API controller for `.zest` and `.zig` files,
 * providing gutter ▶ Play buttons, Testing sidebar hierarchy, live discovery,
 * per-test pass/fail/duration reporting, inline failure locations, cancellation,
 * and native Debug Test sessions.
 * Returns `null` when running on older or mocked hosts without `vscode.tests`.
 */
function initTestController(context) {
  if (!vscode.tests || typeof vscode.tests.createTestController !== "function") {
    return null;
  }

  const controller = vscode.tests.createTestController("zestTests", "Zest Tests");
  testController = controller;
  testItemMeta.clear();
  fileSyncGen.clear();

  controller.resolveHandler = async (item) => {
    if (!item) {
      await discoverWorkspaceTests();
    }
  };
  controller.refreshHandler = async () => {
    await discoverWorkspaceTests();
  };

  const runKind =
    vscode.TestRunProfileKind && vscode.TestRunProfileKind.Run !== undefined
      ? vscode.TestRunProfileKind.Run
      : 1;

  const runHandler = async (request, token) => {
    const run = controller.createTestRun(request);
    try {
      const tasks = buildTestRunTasks(controller, request);
      if (typeof run.enqueued === "function") {
        for (const task of tasks) {
          const items = task.kind === "file" ? [task.fileItem, ...task.childItems] : [task.testItem];
          for (const item of items) {
            if (item) run.enqueued(item);
          }
        }
      }
      for (let idx = 0; idx < tasks.length; idx += 1) {
        if (token && token.isCancellationRequested) {
          if (typeof run.skipped === "function") {
            for (let j = idx; j < tasks.length; j += 1) {
              const items =
                tasks[j].kind === "file" ? [tasks[j].fileItem, ...tasks[j].childItems] : [tasks[j].testItem];
              for (const item of items) {
                if (item) run.skipped(item);
              }
            }
          }
          break;
        }
        const result = await executeTestTask(run, tasks[idx], token);
        if (result.cancelled) {
          if (typeof run.skipped === "function") {
            for (let j = idx + 1; j < tasks.length; j += 1) {
              const items =
                tasks[j].kind === "file" ? [tasks[j].fileItem, ...tasks[j].childItems] : [tasks[j].testItem];
              for (const item of items) {
                if (item) run.skipped(item);
              }
            }
          }
          break;
        }
      }
    } finally {
      run.end();
    }
  };

  const runProfile = controller.createRunProfile("Run", runKind, runHandler, true);
  context.subscriptions.push(
    controller,
    runProfile,
    {
      dispose: () => {
        if (testController === controller) {
          testController = null;
        }
        testItemMeta.clear();
        fileSyncGen.clear();
      },
    }
  );

  if (vscode.TestRunProfileKind && vscode.TestRunProfileKind.Debug !== undefined) {
    // `isDefault` is scoped per `TestRunProfileKind` in VS Code; setting `true` here
    // is required so "Debug Test" appears in the editor gutter menu and Testing sidebar.
    const debugProfile = controller.createRunProfile(
      "Debug",
      vscode.TestRunProfileKind.Debug,
      (request, token) => debugTestRequest(controller, request, token),
      true
    );
    context.subscriptions.push(debugProfile);
  }

  if (vscode.debug && typeof vscode.debug.onDidTerminateDebugSession === "function") {
    context.subscriptions.push(
      vscode.debug.onDidTerminateDebugSession((session) => {
        const program = session && session.configuration && session.configuration.program;
        if (program && activeDebugBinaries.has(program)) {
          activeDebugBinaries.delete(program);
          removeFileQuietly(program);
        }
      })
    );
  }

  // Sync any `.zest`/`.zig` documents already open at activation time.
  if (Array.isArray(vscode.workspace.textDocuments)) {
    for (const doc of vscode.workspace.textDocuments) {
      if (doc && isZestOrZigLanguage(doc.languageId) && !isZonDocument(doc) && typeof doc.getText === "function") {
        syncDocumentTests(doc.uri, doc.getText());
      }
    }
  }

  // Keep discovered tests up to date as users open, edit, save, and close files.
  if (typeof vscode.workspace.onDidOpenTextDocument === "function") {
    context.subscriptions.push(
      vscode.workspace.onDidOpenTextDocument((doc) => {
        if (doc && isZestOrZigLanguage(doc.languageId) && !isZonDocument(doc)) {
          syncDocumentTests(doc.uri, doc.getText());
        }
      })
    );
  }
  if (typeof vscode.workspace.onDidChangeTextDocument === "function") {
    context.subscriptions.push(
      vscode.workspace.onDidChangeTextDocument((event) => {
        if (Array.isArray(event?.contentChanges) && event.contentChanges.length === 0) return;
        const doc = event && event.document;
        if (doc && isZestOrZigLanguage(doc.languageId) && !isZonDocument(doc)) {
          syncDocumentTests(doc.uri, doc.getText());
        }
      })
    );
  }
  if (typeof vscode.workspace.onDidSaveTextDocument === "function") {
    context.subscriptions.push(
      vscode.workspace.onDidSaveTextDocument((doc) => {
        if (doc && isZestOrZigLanguage(doc.languageId) && !isZonDocument(doc)) {
          syncDocumentTests(doc.uri, doc.getText());
        }
      })
    );
  }
  if (typeof vscode.workspace.onDidCloseTextDocument === "function") {
    context.subscriptions.push(
      vscode.workspace.onDidCloseTextDocument((doc) => {
        if (doc && isZestOrZigLanguage(doc.languageId) && !isZonDocument(doc)) {
          syncUriFromDisk(doc.uri, { ignoreOpenDoc: true });
        }
      })
    );
  }

  // Watch filesystem create/change/delete events for closed `.zest`/`.zig` files.
  if (typeof vscode.workspace.createFileSystemWatcher === "function") {
    const watcher = vscode.workspace.createFileSystemWatcher(WORKSPACE_TEST_GLOB);
    context.subscriptions.push(
      watcher,
      watcher.onDidCreate((uri) => {
        syncUriFromDisk(uri);
      }),
      watcher.onDidChange((uri) => {
        syncUriFromDisk(uri);
      }),
      watcher.onDidDelete((uri) => {
        removeFileTestItem(uri);
      })
    );
  }

  return controller;
}

/**
 * Activates the Zest extension, registering commands, status bar, test runner, formatting hook, and LSP client.
 */
async function activate(context) {
  isDeactivating = false;
  outputChannel = vscode.window.createOutputChannel("Zest");
  statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 100);
  setStatusBarState("idle");

  context.subscriptions.push(
    outputChannel,
    statusBarItem,
    vscode.commands.registerCommand(STATUS_BAR_COMMAND, handleStatusBarAction),
    vscode.commands.registerCommand("zest.restartLsp", restartClient),
    vscode.commands.registerCommand("zest.explainCode", explainDiagnosticCode),
    vscode.commands.registerCommand("zest.check", runCheck),
    vscode.commands.registerCommand("zest.test", runTests),
    vscode.commands.registerCommand("zest.doc", runDoc),
    vscode.commands.registerCommand("zest.toggleInlayHints", toggleInlayHints),
    {
      dispose: () => {
        for (const controller of activeControllers) {
          controller.abort();
        }
        activeControllers.clear();
        stopClient().catch(() => {});
      },
    }
  );

  initTestController(context);

  if (
    vscode.debug &&
    typeof vscode.debug.registerDebugAdapterDescriptorFactory === "function" &&
    typeof vscode.DebugAdapterExecutable === "function"
  ) {
    context.subscriptions.push(
      vscode.debug.registerDebugAdapterDescriptorFactory("zest", {
        createDebugAdapterDescriptor() {
          return new vscode.DebugAdapterExecutable(getZestPath(), ["dap"]);
        },
      })
    );
  }

  context.subscriptions.push(
    vscode.workspace.onWillSaveTextDocument((event) => {
      if (!event || !event.document || !isZestOrZigLanguage(event.document.languageId)) return;
      const formatOnSave = vscode.workspace.getConfiguration("zest").get("formatOnSave", false);
      if (!formatOnSave) return;

      const editor = vscode.window.activeTextEditor;
      const tabSize =
        editor && editor.document === event.document && typeof editor.options?.tabSize === "number"
          ? editor.options.tabSize
          : 4;
      const insertSpaces =
        editor &&
        editor.document === event.document &&
        typeof editor.options?.insertSpaces === "boolean"
          ? editor.options.insertSpaces
          : true;

      event.waitUntil(
        vscode.commands.executeCommand(
          "vscode.executeFormatDocumentProvider",
          event.document.uri,
          { tabSize, insertSpaces }
        )
      );
    })
  );

  try {
    await runSerializedLifecycle(() => startClient());
  } catch (err) {
    if (outputChannel) {
      outputChannel.appendLine(`Failed to start Zest Language Server: ${err.message}`);
    }
    if (!isDeactivating) {
      vscode.window.showWarningMessage(
        "Could not start 'zest lsp'. Verify 'zest.path' points to your zest binary."
      );
    }
  }
}

/**
 * Cleanly stops `zest lsp` and cancels any in-flight CLI subprocesses.
 * Serialized through `runSerializedLifecycle` so any in-flight start/restart
 * completes and is torn down before shared UI handles are nulled.
 */
async function deactivate() {
  isDeactivating = true;
  for (const controller of activeControllers) {
    controller.abort();
  }
  activeControllers.clear();
  await runSerializedLifecycle(async () => {
    await stopClient();
  });
  statusBarItem = null;
  outputChannel = null;
  for (const binPath of activeDebugBinaries) {
    removeFileQuietly(binPath);
  }
  activeDebugBinaries.clear();
  testController = null;
  testItemMeta.clear();
  fileSyncGen.clear();
  statusState = "idle";
  lifecyclePromise = null;
}

module.exports = {
  activate,
  deactivate,
  discoverTestsInSource,
  findBuildZigModules,
  findNearestBuildZig,
  initTestController,
  isZestOrZigLanguage,
  isZonDocument,
  parseTestOutput,
  resolveDebuggerType,
  resolveWorkspaceRoot,
  splitArgs,
  toTerminalText,
};
