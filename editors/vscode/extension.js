// VS Code extension entrypoint for Zest (.zest) using the built-in `zest lsp`
// and CLI commands (`check`, `test`, `doc`, `explain`).
"use strict";

const cp = require("child_process");
const fs = require("fs");
const path = require("path");
const vscode = require("vscode");
const { LanguageClient, State, TransportKind } = require("vscode-languageclient/node");

const MAX_BUFFER_BYTES = 4 * 1024 * 1024;
const STATUS_BAR_COMMAND = "zest._statusBarAction";

// Extension-scoped runtime state, reset cleanly on deactivate().
let client = null;
let clientStateListener = null;
let outputChannel = null;
let statusBarItem = null;
let statusState = "idle"; // "idle" | "starting" | "running" | "disabled" | "error"
let isStopping = false;
let isDeactivating = false;
let lifecyclePromise = null;
const activeControllers = new Set();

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
 * progress notification, cancellation via AbortController, and OutputChannel logging.
 */
async function runZestCommand(args, options = {}) {
  const command = getZestPath();
  const title = options.title || `Running ${command} ${args.join(" ")}`;
  const cwd = options.cwd || resolveWorkspaceRoot(options.fileUri);

  const execute = (cancellationToken) =>
    new Promise((resolve) => {
      const controller = new AbortController();
      activeControllers.add(controller);

      let cancelSub = null;
      if (cancellationToken && typeof cancellationToken.onCancellationRequested === "function") {
        cancelSub = cancellationToken.onCancellationRequested(() => {
          controller.abort();
        });
      }

      if (outputChannel) {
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

            if (outputChannel) {
              if (stdout) outputChannel.append(stdout);
              if (stderr) outputChannel.append(stderr);
            }

            const cancelled =
              controller.signal.aborted ||
              (err && (err.name === "AbortError" || err.code === "ABORT_ERR"));

            if (cancelled) {
              if (outputChannel) {
                outputChannel.appendLine("\n[zest] Command cancelled.");
                outputChannel.show(true);
              }
              resolve({ ok: false, cancelled: true, stdout, stderr, err });
              return;
            }

            if (err) {
              if (outputChannel) {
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

            if (outputChannel && options.revealOnSuccess !== false) {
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
        if (outputChannel) {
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

  return execute(null);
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
 * Starts the built-in `zest lsp` LanguageClient for `.zest` documents.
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
  const serverOptions = {
    command,
    args: ["lsp"],
    transport: TransportKind.stdio,
  };

  const clientOptions = {
    documentSelector: [
      { scheme: "file", language: "zest" },
      { scheme: "untitled", language: "zest" },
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
 * Runs `zest check` on the active saved `.zest` file or the current workspace root.
 */
async function runCheck() {
  const editor = vscode.window.activeTextEditor;
  if (editor && editor.document && editor.document.languageId === "zest") {
    if (editor.document.uri.scheme !== "file") {
      vscode.window.showWarningMessage("Save the .zest file before running 'zest check'.");
      return;
    }
    const fsPath = editor.document.uri.fsPath;
    const res = await runZestCommand(["check", fsPath], {
      title: `Zest: Checking ${path.basename(fsPath)}...`,
      fileUri: editor.document.uri,
    });
    if (res.ok) {
      vscode.window.showInformationMessage(`Zest check passed: ${path.basename(fsPath)}`);
    }
    return;
  }

  const workspaceRoot = resolveWorkspaceRoot();
  if (!workspaceRoot) {
    vscode.window.showWarningMessage("Open a .zest file or workspace folder to run 'zest check'.");
    return;
  }

  const args = resolveWorkspaceArgs(workspaceRoot, ["build"], "check");
  if (!args) {
    vscode.window.showWarningMessage(
      "Open a .zest file (or a workspace with build.zest or build.zig) to run 'zest check'."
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
 * Runs `zest test` on the active saved `.zest` file, or workspace tests
 * (`zest build test` when `build.zig` exists, else `src/main.zest` / `src/root.zest`).
 */
async function runTests() {
  const editor = vscode.window.activeTextEditor;
  if (editor && editor.document && editor.document.languageId === "zest") {
    if (editor.document.uri.scheme !== "file") {
      vscode.window.showWarningMessage("Save the .zest file before running 'zest test'.");
      return;
    }
    const fsPath = editor.document.uri.fsPath;
    const res = await runZestCommand(["test", fsPath], {
      title: `Zest: Testing ${path.basename(fsPath)}...`,
      fileUri: editor.document.uri,
    });
    if (res.ok) {
      vscode.window.showInformationMessage(`Zest tests passed: ${path.basename(fsPath)}`);
    }
    return;
  }

  const workspaceRoot = resolveWorkspaceRoot();
  if (!workspaceRoot) {
    vscode.window.showWarningMessage("Open a .zest file or workspace folder to run Zest tests.");
    return;
  }

  const args = resolveWorkspaceArgs(workspaceRoot, ["build", "test"], "test");
  if (!args) {
    vscode.window.showWarningMessage(
      "Open a .zest file (or a workspace with build.zest, build.zig, or src/main.zest) to run Zest tests."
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
 * Runs `zest doc` with optional query/flags (or current `.zest` file / workspace by default).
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
  const hasSavedZest =
    editor &&
    editor.document &&
    editor.document.languageId === "zest" &&
    editor.document.uri.scheme === "file";

  let args;
  if (trimmed.length > 0) {
    try {
      args = ["doc", ...splitArgs(trimmed)];
    } catch (err) {
      vscode.window.showErrorMessage(`Invalid 'zest doc' arguments: ${err.message}`);
      return;
    }
  } else if (hasSavedZest) {
    args = ["doc", editor.document.uri.fsPath];
  } else {
    args = ["doc"];
  }

  const res = await runZestCommand(args, {
    title: "Zest: Running zest doc...",
    fileUri: hasSavedZest ? editor.document.uri : undefined,
  });
  if (res.ok) {
    vscode.window.showInformationMessage("Zest documentation command completed.");
  }
}

/**
 * Toggles Core `.zest` ownership inlay hints via VS Code's language-scoped
 * `[zest]` `editor.inlayHints.enabled` setting so open editors refresh immediately.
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
 * Activates the Zest extension, registering commands, status bar, formatting hook, and LSP client.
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

  context.subscriptions.push(
    vscode.workspace.onWillSaveTextDocument((event) => {
      if (!event || !event.document || event.document.languageId !== "zest") return;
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
  statusState = "idle";
  lifecyclePromise = null;
}

module.exports = {
  activate,
  deactivate,
  resolveWorkspaceRoot,
  splitArgs,
};
