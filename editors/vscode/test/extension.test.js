// Mocked-`vscode` unit tests for the Zest VS Code extension (`extension.js`).
// Runs with zero npm dependencies via Node's built-in test runner (`node --test`).
"use strict";

const { describe, it, beforeEach, afterEach } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const Module = require("node:module");
const os = require("node:os");
const path = require("node:path");

const EXTENSION_PATH = path.resolve(__dirname, "..", "extension.js");

const MockState = {
  Stopped: 1,
  Running: 2,
  Starting: 3,
};

function createHarness(overrides = {}) {
  const registeredCommands = new Map();
  const execCalls = [];
  const infoMessages = [];
  const warnMessages = [];
  const errorMessages = [];
  const outputLines = [];
  const startedClients = [];
  const configUpdates = [];
  let willSaveHandler = null;
  let outputShown = 0;

  const settings = {
    "zest.path": "zest",
    "zest.lsp.enable": true,
    "zest.formatOnSave": false,
    "editor.inlayHints.enabled": "on",
    ...(overrides.settings || {}),
  };

  let inputBoxQueue = [...(overrides.inputBoxResponses || [])];
  let errorMessageResponse = overrides.errorMessageResponse;

  const statusBarItem = {
    text: "",
    tooltip: "",
    command: undefined,
    backgroundColor: undefined,
    shown: false,
    disposed: false,
    show() {
      this.shown = true;
    },
    dispose() {
      this.disposed = true;
    },
  };

  const outputChannel = {
    clear() {
      outputLines.length = 0;
    },
    append(text) {
      outputLines.push(text);
    },
    appendLine(text) {
      outputLines.push(`${text}\n`);
    },
    show() {
      outputShown += 1;
    },
    dispose() {},
  };

  const mockVscode = {
    StatusBarAlignment: { Left: 1, Right: 2 },
    ProgressLocation: { Notification: 15 },
    ConfigurationTarget: { Global: 1, Workspace: 2, WorkspaceFolder: 3 },
    ThemeColor: class ThemeColor {
      constructor(id) {
        this.id = id;
      }
    },
    window: {
      activeTextEditor: overrides.activeTextEditor || undefined,
      createOutputChannel() {
        return outputChannel;
      },
      createStatusBarItem() {
        return statusBarItem;
      },
      async showInputBox(opts) {
        if (inputBoxQueue.length > 0) {
          return inputBoxQueue.shift();
        }
        return opts.value;
      },
      showInformationMessage(msg) {
        infoMessages.push(msg);
        return Promise.resolve(undefined);
      },
      showWarningMessage(msg) {
        warnMessages.push(msg);
        return Promise.resolve(undefined);
      },
      showErrorMessage(msg, ...items) {
        errorMessages.push({ msg, items });
        return Promise.resolve(errorMessageResponse);
      },
      async withProgress(_opts, task) {
        const token = {
          onCancellationRequested() {
            return { dispose() {} };
          },
        };
        return task({}, token);
      },
    },
    workspace: {
      workspaceFolders:
        overrides.workspaceFolders !== undefined
          ? overrides.workspaceFolders
          : [{ uri: { fsPath: "/tmp/zest-workspace" } }],
      getWorkspaceFolder() {
        return mockVscode.workspace.workspaceFolders?.[0];
      },
      getConfiguration(section, scope) {
        return {
          get(key, defaultValue) {
            const fullKey = `${section}.${key}`;
            return fullKey in settings ? settings[fullKey] : defaultValue;
          },
          async update(key, value, target, overrideInLanguage) {
            if (overrides.onConfigUpdate) {
              await overrides.onConfigUpdate(key, value, target, overrideInLanguage);
            }
            settings[`${section}.${key}`] = value;
            configUpdates.push({ section, scope, key, value, target, overrideInLanguage });
          },
        };
      },
      onWillSaveTextDocument(cb) {
        willSaveHandler = cb;
        return { dispose() {} };
      },
    },
    commands: {
      registerCommand(name, cb) {
        registeredCommands.set(name, cb);
        return {
          dispose() {
            registeredCommands.delete(name);
          },
        };
      },
      async executeCommand() {
        return [];
      },
    },
  };

  class MockLanguageClient {
    constructor(id, name, serverOptions, clientOptions) {
      this.id = id;
      this.name = name;
      this.serverOptions = serverOptions;
      this.clientOptions = clientOptions;
      this.started = false;
      this.stopped = false;
      this._stateListeners = [];
      startedClients.push(this);
    }

    onDidChangeState(listener) {
      this._stateListeners.push(listener);
      return {
        dispose: () => {
          const idx = this._stateListeners.indexOf(listener);
          if (idx >= 0) this._stateListeners.splice(idx, 1);
        },
      };
    }

    emitState(newState) {
      for (const listener of [...this._stateListeners]) {
        listener({ oldState: MockState.Running, newState });
      }
    }

    async start() {
      if (overrides.onStart) {
        await overrides.onStart(this, startedClients.length);
      }
      if (overrides.failStart && startedClients.length <= (overrides.failStartCount || 1)) {
        throw new Error(overrides.failStart);
      }
      this.started = true;
      this.emitState(MockState.Running);
    }

    async stop() {
      if (overrides.failStop && startedClients.indexOf(this) < (overrides.failStopCount || 1)) {
        throw new Error(overrides.failStop);
      }
      this.stopped = true;
      this.emitState(MockState.Stopped);
    }
  }

  const mockLanguageClientModule = {
    LanguageClient: MockLanguageClient,
    State: MockState,
    TransportKind: { stdio: 0 },
  };

  const mockChildProcess = {
    execFile(command, args, opts, cb) {
      const record = { command, args, opts, aborted: false };
      execCalls.push(record);
      if (opts && opts.signal) {
        opts.signal.addEventListener("abort", () => {
          record.aborted = true;
        });
      }
      if (overrides.onExecFile) {
        return overrides.onExecFile(command, args, opts, cb, record);
      }
      cb(null, "ok\n", "");
      return {};
    },
  };

  const origLoad = Module._load;
  Module._load = function patchedLoad(request, parent, isMain) {
    if (request === "vscode") return mockVscode;
    if (request === "vscode-languageclient/node") return mockLanguageClientModule;
    if (request === "child_process") return mockChildProcess;
    return origLoad.call(this, request, parent, isMain);
  };

  delete require.cache[EXTENSION_PATH];
  const ext = require(EXTENSION_PATH);

  const context = {
    subscriptions: [],
  };

  function restore() {
    Module._load = origLoad;
    delete require.cache[EXTENSION_PATH];
  }

  return {
    ext,
    context,
    mockVscode,
    settings,
    registeredCommands,
    execCalls,
    infoMessages,
    warnMessages,
    errorMessages,
    outputLines,
    getOutputShown: () => outputShown,
    statusBarItem,
    startedClients,
    configUpdates,
    getWillSaveHandler: () => willSaveHandler,
    setInputBoxResponses(list) {
      inputBoxQueue = [...list];
    },
    setErrorMessageResponse(resp) {
      errorMessageResponse = resp;
    },
    restore,
  };
}

describe("Zest VS Code extension", () => {
  let harness = null;

  beforeEach(() => {
    harness = null;
  });

  afterEach(async () => {
    if (harness) {
      await harness.ext.deactivate();
      harness.restore();
    }
  });

  it("splitArgs parses quotes/escapes cleanly and treats shell metacharacters literally", () => {
    harness = createHarness();
    const { splitArgs } = harness.ext;

    assert.deepEqual(splitArgs("std.zest.SlotMap -src"), ["std.zest.SlotMap", "-src"]);
    assert.deepEqual(splitArgs('--out "my docs/api" \'--version=0.4.0\''), [
      "--out",
      "my docs/api",
      "--version=0.4.0",
    ]);
    assert.deepEqual(splitArgs("foo; rm -rf /"), ["foo;", "rm", "-rf", "/"]);
    assert.throws(() => splitArgs('std.zest "unclosed'), /Unclosed quote/);
  });

  it("activates, registers all 0.4 commands, sets status bar, and starts zest lsp", async () => {
    harness = createHarness();
    await harness.ext.activate(harness.context);

    for (const cmd of [
      "zest.restartLsp",
      "zest.explainCode",
      "zest.check",
      "zest.test",
      "zest.doc",
      "zest.toggleInlayHints",
    ]) {
      assert.ok(harness.registeredCommands.has(cmd), `missing command: ${cmd}`);
    }

    assert.equal(harness.startedClients.length, 1);
    const client = harness.startedClients[0];
    assert.equal(client.serverOptions.command, "zest");
    assert.deepEqual(client.serverOptions.args, ["lsp"]);
    assert.deepEqual(client.clientOptions.documentSelector, [
      { scheme: "file", language: "zest" },
      { scheme: "untitled", language: "zest" },
    ]);

    assert.equal(harness.statusBarItem.shown, true);
    assert.equal(harness.statusBarItem.text, "$(flame) Zest LSP");
    assert.equal(harness.statusBarItem.backgroundColor, undefined);
  });

  it("shows status bar error state on LSP crash and restarts when clicked", async () => {
    harness = createHarness({ errorMessageResponse: "Restart Language Server" });
    await harness.ext.activate(harness.context);

    // Simulate unexpected LSP crash.
    harness.startedClients[0].emitState(MockState.Stopped);
    assert.equal(harness.statusBarItem.text, "$(error) Zest LSP");
    assert.equal(harness.statusBarItem.backgroundColor?.id, "statusBarItem.errorBackground");

    // Clicking the status bar reveals output and triggers restart on confirmation.
    const statusAction = harness.registeredCommands.get("zest._statusBarAction");
    await statusAction();
    assert.ok(harness.getOutputShown() >= 1);
    assert.equal(harness.startedClients.length, 2);
    assert.equal(harness.statusBarItem.text, "$(flame) Zest LSP");
  });

  it("shows status bar error state when initial zest lsp startup fails", async () => {
    harness = createHarness({ failStart: "spawn zest ENOENT" });
    await harness.ext.activate(harness.context);

    assert.equal(harness.statusBarItem.text, "$(error) Zest LSP");
    assert.equal(harness.warnMessages.length, 1);
  });

  it("zest.check runs execFile on active .zest file, warns on untitled, and handles workspace fallback", async () => {
    const repoRoot = path.resolve(__dirname, "..", "..", "..");
    harness = createHarness({
      workspaceFolders: [{ uri: { fsPath: repoRoot } }],
      activeTextEditor: {
        document: {
          languageId: "zest",
          uri: { scheme: "file", fsPath: path.join(repoRoot, "src", "main.zest") },
        },
      },
    });
    await harness.ext.activate(harness.context);

    const checkCmd = harness.registeredCommands.get("zest.check");
    await checkCmd();
    assert.equal(harness.execCalls.length, 1);
    assert.equal(harness.execCalls[0].command, "zest");
    assert.deepEqual(harness.execCalls[0].args, ["check", path.join(repoRoot, "src", "main.zest")]);

    // Untitled .zest file should warn rather than invoke compiler on unsaved path.
    harness.mockVscode.window.activeTextEditor = {
      document: {
        languageId: "zest",
        uri: { scheme: "untitled", fsPath: "Untitled-1" },
      },
    };
    await checkCmd();
    assert.equal(harness.execCalls.length, 1);
    assert.match(harness.warnMessages[0], /Save the \.zest file/);

    // No active editor in a workspace with build.zig runs `zest build`.
    harness.mockVscode.window.activeTextEditor = undefined;
    await checkCmd();
    assert.equal(harness.execCalls.length, 2);
    assert.deepEqual(harness.execCalls[1].args, ["build"]);

    // Workspace without build.zig or src/{main,root}.zest warns cleanly instead of passing a dir.
    harness.mockVscode.workspace.workspaceFolders = [{ uri: { fsPath: "/nonexistent/empty-ws" } }];
    await checkCmd();
    assert.equal(harness.execCalls.length, 2);
    assert.match(harness.warnMessages[1], /build\.zig/);
  });

  it("zest.test runs execFile on active .zest file and handles build.zig, src/main.zest, and empty-workspace fallbacks", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-test-"));
    const wsBuild = path.join(tmpBase, "with-build");
    const wsMain = path.join(tmpBase, "with-main");
    const wsEmpty = path.join(tmpBase, "empty");
    fs.mkdirSync(wsBuild, { recursive: true });
    fs.writeFileSync(path.join(wsBuild, "build.zig"), "// stub\n");
    fs.mkdirSync(path.join(wsMain, "src"), { recursive: true });
    fs.writeFileSync(path.join(wsMain, "src", "main.zest"), "// stub\n");
    fs.mkdirSync(wsEmpty, { recursive: true });

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: wsBuild } }],
        activeTextEditor: {
          document: {
            languageId: "zest",
            uri: { scheme: "file", fsPath: path.join(wsBuild, "foo_test.zest") },
          },
        },
      });
      await harness.ext.activate(harness.context);

      const testCmd = harness.registeredCommands.get("zest.test");
      await testCmd();
      assert.deepEqual(harness.execCalls[0].args, ["test", path.join(wsBuild, "foo_test.zest")]);

      // Workspace with build.zig -> `zest build test`
      harness.mockVscode.window.activeTextEditor = undefined;
      await testCmd();
      assert.deepEqual(harness.execCalls[1].args, ["build", "test"]);

      // Workspace with src/main.zest (no build.zig) -> `zest test <fullPath>`
      harness.mockVscode.workspace.workspaceFolders = [{ uri: { fsPath: wsMain } }];
      await testCmd();
      assert.deepEqual(harness.execCalls[2].args, ["test", path.join(wsMain, "src", "main.zest")]);

      // Empty workspace -> warns cleanly without spawning invalid 0-arg `zest test`
      harness.mockVscode.workspace.workspaceFolders = [{ uri: { fsPath: wsEmpty } }];
      await testCmd();
      assert.equal(harness.execCalls.length, 3);
      assert.ok(harness.warnMessages.length >= 1);
      assert.match(harness.warnMessages[harness.warnMessages.length - 1], /build\.zig|\.zest/);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("zest.check and zest.test recognize build.zest workspaces", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-buildzest-"));
    fs.writeFileSync(path.join(tmpBase, "build.zest"), "// stub\n");
    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        activeTextEditor: undefined,
      });
      await harness.ext.activate(harness.context);

      await harness.registeredCommands.get("zest.check")();
      assert.deepEqual(harness.execCalls[0].args, ["build"]);

      await harness.registeredCommands.get("zest.test")();
      assert.deepEqual(harness.execCalls[1].args, ["build", "test"]);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("zest.doc handles default file, quoted args, cancellation, and invalid quotes", async () => {
    harness = createHarness({
      activeTextEditor: {
        document: {
          languageId: "zest",
          uri: { scheme: "file", fsPath: "/tmp/zest-workspace/lib.zest" },
        },
      },
      inputBoxResponses: ["", 'std.zest.SlotMap --out "docs/api"', undefined, '"unclosed'],
    });
    await harness.ext.activate(harness.context);

    const docCmd = harness.registeredCommands.get("zest.doc");

    // 1. Blank input -> doc current file
    await docCmd();
    assert.deepEqual(harness.execCalls[0].args, ["doc", "/tmp/zest-workspace/lib.zest"]);

    // 2. Quoted args -> safely tokenized without shell
    await docCmd();
    assert.deepEqual(harness.execCalls[1].args, ["doc", "std.zest.SlotMap", "--out", "docs/api"]);

    // 3. Cancelled prompt -> no exec
    await docCmd();
    assert.equal(harness.execCalls.length, 2);

    // 4. Unclosed quote -> error message, no exec
    await docCmd();
    assert.equal(harness.execCalls.length, 2);
    assert.equal(harness.errorMessages.length, 1);
  });

  it("zest.toggleInlayHints toggles language-scoped [zest] editor.inlayHints.enabled", async () => {
    harness = createHarness();
    await harness.ext.activate(harness.context);

    const toggleCmd = harness.registeredCommands.get("zest.toggleInlayHints");

    await toggleCmd();
    assert.equal(harness.settings["editor.inlayHints.enabled"], "off");
    assert.equal(harness.configUpdates[0].overrideInLanguage, true);
    assert.deepEqual(harness.configUpdates[0].scope, { languageId: "zest" });

    await toggleCmd();
    assert.equal(harness.settings["editor.inlayHints.enabled"], "on");
    assert.equal(harness.configUpdates[1].overrideInLanguage, true);
  });

  it("zest.explainCode runs explain <code> or explain --list", async () => {
    harness = createHarness({ inputBoxResponses: ["zest.core.leak", ""] });
    await harness.ext.activate(harness.context);

    const explainCmd = harness.registeredCommands.get("zest.explainCode");
    await explainCmd();
    assert.deepEqual(harness.execCalls[0].args, ["explain", "zest.core.leak"]);

    await explainCmd();
    assert.deepEqual(harness.execCalls[1].args, ["explain", "--list"]);
  });

  it("zest.restartLsp respects zest.lsp.enable = false and deactivate aborts in-flight commands", async () => {
    let pendingCb = null;
    harness = createHarness({
      onExecFile(_cmd, _args, _opts, cb) {
        pendingCb = cb;
      },
    });
    await harness.ext.activate(harness.context);

    // Disabling LSP and restarting should not spawn a second server.
    harness.settings["zest.lsp.enable"] = false;
    await harness.registeredCommands.get("zest.restartLsp")();
    assert.equal(harness.startedClients.length, 1);
    assert.equal(harness.startedClients[0].stopped, true);
    assert.equal(harness.statusBarItem.text, "$(circle-slash) Zest LSP");

    // Start an in-flight command, then deactivate() and verify AbortController fired.
    harness.mockVscode.window.activeTextEditor = {
      document: {
        languageId: "zest",
        uri: { scheme: "file", fsPath: "/tmp/zest-workspace/check.zest" },
      },
    };
    const checkPromise = harness.registeredCommands.get("zest.check")();
    await harness.ext.deactivate();
    assert.equal(harness.execCalls[0].aborted, true);
    pendingCb(Object.assign(new Error("aborted"), { name: "AbortError" }), "", "");
    await checkPromise;
  });

  it("handles synchronous execFile errors without leaking state", async () => {
    harness = createHarness({
      activeTextEditor: {
        document: {
          languageId: "zest",
          uri: { scheme: "file", fsPath: "/tmp/zest-workspace/sync_err.zest" },
        },
      },
      onExecFile() {
        throw new Error("EACCES synchronous spawn failure");
      },
    });
    await harness.ext.activate(harness.context);

    await harness.registeredCommands.get("zest.check")();
    assert.ok(harness.outputLines.some((line) => line.includes("EACCES synchronous spawn failure")));
  });

  it("zest.restartLsp recovers and starts a fresh client even when active.stop() rejects", async () => {
    harness = createHarness({
      failStop: "LanguageClient crashed during stop",
      failStopCount: 1,
    });
    await harness.ext.activate(harness.context);
    assert.equal(harness.startedClients.length, 1);

    await harness.registeredCommands.get("zest.restartLsp")();
    assert.equal(harness.startedClients.length, 2);
    assert.equal(harness.startedClients[1].started, true);
    assert.equal(harness.statusBarItem.text, "$(flame) Zest LSP");
    assert.ok(
      harness.outputLines.some((line) => line.includes("LanguageClient crashed during stop")),
      "expected stop failure to be logged to outputChannel"
    );
  });

  it("deactivate() racing with in-flight startClient() stops the client without leaking or throwing on null outputChannel", async () => {
    let releaseStart = null;
    let notifyStartEntered = null;
    const startEntered = new Promise((resolve) => {
      notifyStartEntered = resolve;
    });
    harness = createHarness({
      onStart() {
        notifyStartEntered();
        return new Promise((resolve) => {
          releaseStart = resolve;
        });
      },
    });

    const activatePromise = harness.ext.activate(harness.context);
    await startEntered;
    assert.equal(harness.startedClients.length, 1);
    const inFlightClient = harness.startedClients[0];

    // Begin deactivation while start() is still pending.
    const deactivatePromise = harness.ext.deactivate();
    releaseStart();

    await Promise.all([activatePromise, deactivatePromise]);
    assert.equal(inFlightClient.stopped, true, "in-flight client must be stopped on deactivate");
  });

  it("deactivate() racing with failing startClient() does not throw on null outputChannel", async () => {
    let rejectStart = null;
    let notifyStartEntered = null;
    const startEntered = new Promise((resolve) => {
      notifyStartEntered = resolve;
    });
    harness = createHarness({
      onStart() {
        notifyStartEntered();
        return new Promise((_resolve, reject) => {
          rejectStart = reject;
        });
      },
    });

    const activatePromise = harness.ext.activate(harness.context);
    await startEntered;
    const deactivatePromise = harness.ext.deactivate();
    rejectStart(new Error("spawn ENOENT"));

    await assert.doesNotReject(async () => {
      await Promise.all([activatePromise, deactivatePromise]);
    });
  });

  it("deactivate() racing with in-flight restartClient() stops the restarted client cleanly", async () => {
    let releaseRestartStart = null;
    let notifySecondStart = null;
    const secondStartEntered = new Promise((resolve) => {
      notifySecondStart = resolve;
    });
    harness = createHarness({
      onStart(_client, count) {
        if (count === 2) {
          notifySecondStart();
          return new Promise((resolve) => {
            releaseRestartStart = resolve;
          });
        }
        return Promise.resolve();
      },
    });

    await harness.ext.activate(harness.context);
    const restartPromise = harness.registeredCommands.get("zest.restartLsp")();
    await secondStartEntered;

    const deactivatePromise = harness.ext.deactivate();
    releaseRestartStart();

    await Promise.all([restartPromise, deactivatePromise]);
    assert.equal(harness.startedClients.length, 2);
    assert.equal(harness.startedClients[0].stopped, true);
    assert.equal(harness.startedClients[1].stopped, true);
  });

  it("resolveWorkspaceRoot ignores non-file (untitled) URIs when no workspace is open", async () => {
    harness = createHarness({
      workspaceFolders: [],
      activeTextEditor: {
        document: {
          languageId: "zest",
          uri: { scheme: "untitled", fsPath: "Untitled-1" },
        },
      },
    });
    await harness.ext.activate(harness.context);

    assert.equal(
      harness.ext.resolveWorkspaceRoot({ scheme: "untitled", fsPath: "Untitled-1" }),
      undefined
    );
    assert.equal(
      harness.ext.resolveWorkspaceRoot({ scheme: "file", fsPath: "/tmp/foo/main.zest" }),
      "/tmp/foo"
    );
  });

  it("zest.toggleInlayHints treats legacy boolean false as disabled and falls back to Global on Workspace update failure", async () => {
    harness = createHarness({
      settings: {
        "editor.inlayHints.enabled": false,
      },
      onConfigUpdate(_key, _value, target) {
        if (target === 2) {
          throw new Error("Unable to write to Workspace Settings");
        }
      },
    });
    await harness.ext.activate(harness.context);

    const toggleCmd = harness.registeredCommands.get("zest.toggleInlayHints");
    await toggleCmd();

    assert.equal(harness.settings["editor.inlayHints.enabled"], "on");
    assert.equal(harness.configUpdates.length, 1);
    assert.equal(harness.configUpdates[0].target, harness.mockVscode.ConfigurationTarget.Global);
    assert.equal(harness.configUpdates[0].overrideInLanguage, true);
  });
});
