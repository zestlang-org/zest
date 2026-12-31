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
  const testControllers = [];
  const docOpenListeners = [];
  const docChangeListeners = [];
  const docSaveListeners = [];
  const docCloseListeners = [];
  const watchers = [];
  const debugSessions = [];
  const terminateDebugListeners = [];
  const debugAdapterFactories = new Map();
  let willSaveHandler = null;
  let outputShown = 0;

  const settings = {
    "zest.path": "zest",
    "zest.lsp.enable": true,
    "zest.formatOnSave": false,
    "zest.debug.type": "auto",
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

  class MockPosition {
    constructor(line, character) {
      this.line = line;
      this.character = character;
    }
  }

  class MockRange {
    constructor(startLine, startChar, endLine, endChar) {
      if (typeof startLine === "object" && startLine !== null) {
        this.start = startLine;
        this.end = startChar;
      } else {
        this.start = new MockPosition(startLine, startChar);
        this.end = new MockPosition(endLine, endChar);
      }
    }
  }

  class MockLocation {
    constructor(uri, rangeOrPosition) {
      this.uri = uri;
      this.range = rangeOrPosition;
    }
  }

  class MockUri {
    constructor(scheme, fsPath) {
      this.scheme = scheme;
      this.fsPath = fsPath;
      this.path = fsPath;
    }
    toString() {
      return `${this.scheme}://${this.fsPath}`;
    }
    static file(fsPath) {
      return new MockUri("file", fsPath);
    }
  }

  class MockTestMessage {
    constructor(message) {
      this.message = message;
      this.location = undefined;
    }
  }

  class MockDebugAdapterExecutable {
    constructor(command, args) {
      this.command = command;
      this.args = args;
    }
  }

  function createMockItemCollection() {
    const map = new Map();
    return {
      get size() {
        return map.size;
      },
      get(id) {
        return map.get(id);
      },
      add(item) {
        map.set(item.id, item);
      },
      delete(id) {
        map.delete(id);
      },
      replace(items) {
        map.clear();
        for (const item of items) {
          map.set(item.id, item);
        }
      },
      forEach(cb) {
        for (const [id, item] of map.entries()) {
          cb(item, id);
        }
      },
      [Symbol.iterator]() {
        return map.entries();
      },
    };
  }

  const mockVscode = {
    StatusBarAlignment: { Left: 1, Right: 2 },
    ProgressLocation: { Notification: 15 },
    ConfigurationTarget: { Global: 1, Workspace: 2, WorkspaceFolder: 3 },
    TestRunProfileKind: overrides.testRunProfileKind || { Run: 1, Debug: 2, Coverage: 3 },
    Position: MockPosition,
    Range: MockRange,
    Location: MockLocation,
    Uri: MockUri,
    TestMessage: MockTestMessage,
    DebugAdapterExecutable: MockDebugAdapterExecutable,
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
      textDocuments: overrides.textDocuments ? [...overrides.textDocuments] : [],
      async findFiles(include, exclude) {
        if (overrides.findFiles) {
          return overrides.findFiles(include, exclude);
        }
        return [];
      },
      onDidOpenTextDocument(cb) {
        docOpenListeners.push(cb);
        return {
          dispose() {
            const idx = docOpenListeners.indexOf(cb);
            if (idx >= 0) docOpenListeners.splice(idx, 1);
          },
        };
      },
      onDidChangeTextDocument(cb) {
        docChangeListeners.push(cb);
        return {
          dispose() {
            const idx = docChangeListeners.indexOf(cb);
            if (idx >= 0) docChangeListeners.splice(idx, 1);
          },
        };
      },
      onDidSaveTextDocument(cb) {
        docSaveListeners.push(cb);
        return {
          dispose() {
            const idx = docSaveListeners.indexOf(cb);
            if (idx >= 0) docSaveListeners.splice(idx, 1);
          },
        };
      },
      onDidCloseTextDocument(cb) {
        docCloseListeners.push(cb);
        return {
          dispose() {
            const idx = docCloseListeners.indexOf(cb);
            if (idx >= 0) docCloseListeners.splice(idx, 1);
          },
        };
      },
      createFileSystemWatcher(pattern) {
        const createListeners = [];
        const changeListeners = [];
        const deleteListeners = [];
        const watcher = {
          pattern,
          disposed: false,
          onDidCreate(cb) {
            createListeners.push(cb);
            return { dispose() {} };
          },
          onDidChange(cb) {
            changeListeners.push(cb);
            return { dispose() {} };
          },
          onDidDelete(cb) {
            deleteListeners.push(cb);
            return { dispose() {} };
          },
          emitCreate(uri) {
            for (const cb of createListeners) cb(uri);
          },
          emitChange(uri) {
            for (const cb of changeListeners) cb(uri);
          },
          emitDelete(uri) {
            for (const cb of deleteListeners) cb(uri);
          },
          dispose() {
            this.disposed = true;
          },
        };
        watchers.push(watcher);
        return watcher;
      },
    },
    tests:
      overrides.disableTests
        ? undefined
        : {
            createTestController(id, label) {
              const runs = [];
              const profiles = [];
              const controller = {
                id,
                label,
                items: createMockItemCollection(),
                resolveHandler: undefined,
                refreshHandler: undefined,
                disposed: false,
                runs,
                profiles,
                createTestItem(itemId, itemLabel, uri) {
                  return {
                    id: itemId,
                    label: itemLabel,
                    uri,
                    range: undefined,
                    canResolveChildren: false,
                    children: createMockItemCollection(),
                  };
                },
                createRunProfile(name, kind, runHandler, isDefault) {
                  const profile = { name, kind, runHandler, isDefault, disposed: false, dispose() { this.disposed = true; } };
                  profiles.push(profile);
                  return profile;
                },
                createTestRun(request) {
                  const events = [];
                  const output = [];
                  const run = {
                    request,
                    events,
                    output,
                    ended: false,
                    enqueued(item) {
                      events.push({ type: "enqueued", item });
                    },
                    started(item) {
                      events.push({ type: "started", item });
                    },
                    passed(item, duration) {
                      events.push({ type: "passed", item, duration });
                    },
                    failed(item, message, duration) {
                      events.push({ type: "failed", item, message, duration });
                    },
                    errored(item, message, duration) {
                      events.push({ type: "errored", item, message, duration });
                    },
                    skipped(item) {
                      events.push({ type: "skipped", item });
                    },
                    appendOutput(text) {
                      output.push(text);
                    },
                    end() {
                      this.ended = true;
                      events.push({ type: "end" });
                    },
                  };
                  runs.push(run);
                  return run;
                },
                dispose() {
                  this.disposed = true;
                },
              };
              testControllers.push(controller);
              return controller;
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
    extensions: {
      getExtension(id) {
        const installed = overrides.installedExtensions || [];
        return installed.includes(id) ? { id } : undefined;
      },
    },
    debug: {
      async startDebugging(folder, config) {
        debugSessions.push({ folder, config });
        if (overrides.onStartDebugging) {
          return overrides.onStartDebugging(folder, config);
        }
        return true;
      },
      registerDebugAdapterDescriptorFactory(type, factory) {
        debugAdapterFactories.set(type, factory);
        return {
          dispose() {
            debugAdapterFactories.delete(type);
          },
        };
      },
      onDidTerminateDebugSession(cb) {
        terminateDebugListeners.push(cb);
        return {
          dispose() {
            const idx = terminateDebugListeners.indexOf(cb);
            if (idx >= 0) terminateDebugListeners.splice(idx, 1);
          },
        };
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
    testControllers,
    watchers,
    debugSessions,
    debugAdapterFactories,
    emitTerminateDebugSession(session) {
      for (const cb of [...terminateDebugListeners]) cb(session);
    },
    docOpenListeners,
    docChangeListeners,
    docSaveListeners,
    emitDocOpen(doc) {
      for (const cb of [...docOpenListeners]) cb(doc);
    },
    emitDocChange(event) {
      for (const cb of [...docChangeListeners]) cb(event);
    },
    emitDocSave(doc) {
      for (const cb of [...docSaveListeners]) cb(doc);
    },
    emitDocClose(doc) {
      for (const cb of [...docCloseListeners]) cb(doc);
    },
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
    assert.equal(client.serverOptions.transport, undefined);
    assert.deepEqual(client.serverOptions, { command: "zest", args: ["lsp"] });
    assert.deepEqual(client.clientOptions.documentSelector, [
      { scheme: "file", language: "zest" },
      { scheme: "untitled", language: "zest" },
      { scheme: "file", language: "zig" },
      { scheme: "untitled", language: "zig" },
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
    assert.match(harness.warnMessages[0], /Save the \.zest\/\.zig file/);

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

  it("isZestOrZigLanguage accepts only zest and zig language IDs", () => {
    harness = createHarness();
    const { isZestOrZigLanguage } = harness.ext;

    assert.equal(isZestOrZigLanguage("zest"), true);
    assert.equal(isZestOrZigLanguage("zig"), true);
    assert.equal(isZestOrZigLanguage("zon"), false);
    assert.equal(isZestOrZigLanguage("javascript"), false);
    assert.equal(isZestOrZigLanguage(""), false);
    assert.equal(isZestOrZigLanguage(undefined), false);
    assert.equal(isZestOrZigLanguage(null), false);
  });

  it("zest.check, zest.test, and zest.doc operate on active .zig files and warn on untitled .zig", async () => {
    const zigPath = "/tmp/zest-workspace/build.zig";
    harness = createHarness({
      activeTextEditor: {
        document: {
          languageId: "zig",
          uri: { scheme: "file", fsPath: zigPath },
        },
      },
      inputBoxResponses: [""],
    });
    await harness.ext.activate(harness.context);

    await harness.registeredCommands.get("zest.check")();
    assert.deepEqual(harness.execCalls[0].args, ["check", zigPath]);

    await harness.registeredCommands.get("zest.test")();
    assert.deepEqual(harness.execCalls[1].args, ["test", zigPath]);

    await harness.registeredCommands.get("zest.doc")();
    assert.deepEqual(harness.execCalls[2].args, ["doc", zigPath]);

    // Untitled .zig files should warn without spawning `zest`.
    harness.mockVscode.window.activeTextEditor = {
      document: {
        languageId: "zig",
        uri: { scheme: "untitled", fsPath: "Untitled-2" },
      },
    };
    await harness.registeredCommands.get("zest.check")();
    await harness.registeredCommands.get("zest.test")();
    assert.equal(harness.execCalls.length, 3);
    assert.match(harness.warnMessages[0], /Save the \.zest\/\.zig file/);
    assert.match(harness.warnMessages[1], /Save the \.zest\/\.zig file/);
  });

  it("formatOnSave formats .zest and .zig (.zon) documents and skips other languages", async () => {
    const formatCalls = [];
    harness = createHarness({
      settings: {
        "zest.formatOnSave": true,
      },
    });
    harness.mockVscode.commands.executeCommand = async (cmd, uri, opts) => {
      formatCalls.push({ cmd, uri, opts });
      return [];
    };
    await harness.ext.activate(harness.context);

    const onWillSave = harness.getWillSaveHandler();
    const waitPromises = [];
    const makeEvent = (languageId, fsPath) => ({
      document: { languageId, uri: { scheme: "file", fsPath } },
      waitUntil(p) {
        waitPromises.push(p);
      },
    });

    onWillSave(makeEvent("zest", "/tmp/zest-workspace/a.zest"));
    onWillSave(makeEvent("zig", "/tmp/zest-workspace/b.zig"));
    onWillSave(makeEvent("zig", "/tmp/zest-workspace/build.zig.zon"));
    onWillSave(makeEvent("javascript", "/tmp/zest-workspace/c.js"));
    await Promise.all(waitPromises);

    assert.equal(formatCalls.length, 3);
    assert.equal(formatCalls[0].cmd, "vscode.executeFormatDocumentProvider");
    assert.equal(formatCalls[0].uri.fsPath, "/tmp/zest-workspace/a.zest");
    assert.equal(formatCalls[1].uri.fsPath, "/tmp/zest-workspace/b.zig");
    assert.equal(formatCalls[2].uri.fsPath, "/tmp/zest-workspace/build.zig.zon");
  });

  it("isZonDocument detects .zon URIs case-insensitively and ignores .zig/.zest/missing URIs", () => {
    harness = createHarness();
    const { isZonDocument } = harness.ext;

    assert.equal(
      isZonDocument({ uri: { scheme: "file", fsPath: "/tmp/proj/build.zig.zon" } }),
      true
    );
    assert.equal(
      isZonDocument({ uri: { scheme: "file", fsPath: "/tmp/proj/CONFIG.ZON" } }),
      true
    );
    assert.equal(
      isZonDocument({ uri: { scheme: "untitled", fsPath: "Untitled.zon" } }),
      true
    );
    assert.equal(
      isZonDocument({ uri: { scheme: "file", fsPath: "/tmp/proj/build.zig" } }),
      false
    );
    assert.equal(
      isZonDocument({ uri: { scheme: "file", fsPath: "/tmp/proj/main.zest" } }),
      false
    );
    assert.equal(isZonDocument(null), false);
    assert.equal(isZonDocument({}), false);
  });

  it("zest.check, zest.test, and zest.doc fall back to workspace for .zon using the active file's folder", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-zon-"));
    const wsFirst = path.join(tmpBase, "first");
    const wsSecond = path.join(tmpBase, "second");
    const wsStandalone = path.join(tmpBase, "standalone");
    fs.mkdirSync(wsFirst, { recursive: true });
    fs.mkdirSync(wsSecond, { recursive: true });
    fs.writeFileSync(path.join(wsSecond, "build.zig"), "// second project\n");
    fs.writeFileSync(path.join(wsSecond, "build.zig.zon"), ".{}\n");
    fs.mkdirSync(wsStandalone, { recursive: true });
    fs.writeFileSync(path.join(wsStandalone, "build.zig"), "// standalone project\n");
    fs.writeFileSync(path.join(wsStandalone, "build.zig.zon"), ".{}\n");

    try {
      const multiRootZon = path.join(wsSecond, "build.zig.zon");
      harness = createHarness({
        workspaceFolders: [
          { uri: { fsPath: wsFirst } },
          { uri: { fsPath: wsSecond } },
        ],
        activeTextEditor: {
          document: {
            languageId: "zig",
            uri: { scheme: "file", fsPath: multiRootZon },
          },
        },
        inputBoxResponses: ["", ""],
      });
      harness.mockVscode.workspace.getWorkspaceFolder = (uri) =>
        harness.mockVscode.workspace.workspaceFolders.find(
          (f) => uri && uri.fsPath && uri.fsPath.startsWith(f.uri.fsPath + path.sep)
        );
      await harness.ext.activate(harness.context);

      // Multi-root workspace: .zon resolves to wsSecond (not wsFirst) and runs workspace commands.
      await harness.registeredCommands.get("zest.check")();
      assert.deepEqual(harness.execCalls[0].args, ["build"]);
      assert.equal(harness.execCalls[0].opts.cwd, wsSecond);

      await harness.registeredCommands.get("zest.test")();
      assert.deepEqual(harness.execCalls[1].args, ["build", "test"]);
      assert.equal(harness.execCalls[1].opts.cwd, wsSecond);

      await harness.registeredCommands.get("zest.doc")();
      assert.deepEqual(harness.execCalls[2].args, ["doc"]);
      assert.equal(harness.execCalls[2].opts.cwd, wsSecond);

      // Standalone .zon outside any open workspace resolves cwd via dirname(fsPath).
      harness.mockVscode.workspace.workspaceFolders = [];
      harness.mockVscode.window.activeTextEditor = {
        document: {
          languageId: "zig",
          uri: { scheme: "file", fsPath: path.join(wsStandalone, "build.zig.zon") },
        },
      };
      await harness.registeredCommands.get("zest.check")();
      assert.deepEqual(harness.execCalls[3].args, ["build"]);
      assert.equal(harness.execCalls[3].opts.cwd, wsStandalone);

      await harness.registeredCommands.get("zest.test")();
      assert.deepEqual(harness.execCalls[4].args, ["build", "test"]);
      assert.equal(harness.execCalls[4].opts.cwd, wsStandalone);

      await harness.registeredCommands.get("zest.doc")();
      assert.deepEqual(harness.execCalls[5].args, ["doc"]);
      assert.equal(harness.execCalls[5].opts.cwd, wsStandalone);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("manifest, grammars, and snippets support .zest/.zig/.zon without stale pre-split GPU entries", () => {
    const extDir = path.resolve(__dirname, "..");
    const pkg = JSON.parse(fs.readFileSync(path.join(extDir, "package.json"), "utf8"));
    const zestGrammar = JSON.parse(
      fs.readFileSync(path.join(extDir, "syntaxes", "zest.tmLanguage.json"), "utf8")
    );
    const zigGrammar = JSON.parse(
      fs.readFileSync(path.join(extDir, "syntaxes", "zig.tmLanguage.json"), "utf8")
    );
    const snippets = JSON.parse(
      fs.readFileSync(path.join(extDir, "snippets", "zest.json"), "utf8")
    );

    // Languages & activation events
    const zestLang = pkg.contributes.languages.find((l) => l.id === "zest");
    const zigLang = pkg.contributes.languages.find((l) => l.id === "zig");
    assert.ok(zestLang && zestLang.extensions.includes(".zest"));
    assert.ok(zigLang && zigLang.extensions.includes(".zig") && zigLang.extensions.includes(".zon"));
    assert.ok(pkg.activationEvents.includes("onLanguage:zest"));
    assert.ok(pkg.activationEvents.includes("onLanguage:zig"));

    // Unique grammar scopeNames and thin wrappers pointing to source.zest
    const scopeNames = pkg.contributes.grammars.map((g) => g.scopeName);
    assert.equal(new Set(scopeNames).size, scopeNames.length, "grammar scopeNames must be unique");
    assert.deepEqual(scopeNames, ["source.zest", "source.zig", "source.zest.zon"]);
    assert.equal(zigGrammar.scopeName, "source.zig");
    assert.deepEqual(zigGrammar.patterns, [{ include: "source.zest" }]);
    const zestZonGrammar = JSON.parse(
      fs.readFileSync(path.join(extDir, "syntaxes", "zest-zon.tmLanguage.json"), "utf8")
    );
    assert.equal(zestZonGrammar.scopeName, "source.zest.zon");
    assert.deepEqual(zestZonGrammar.patterns, [{ include: "source.zest" }]);

    // Breakpoint gutter support enabled for both .zest and .zig files
    const bpLangs = (pkg.contributes.breakpoints || []).map((b) => b.language);
    assert.ok(bpLangs.includes("zest"), "contributes.breakpoints must include 'zest'");
    assert.ok(bpLangs.includes("zig"), "contributes.breakpoints must include 'zig'");

    // Built-in `zest` debugger contribution discoverable in Run & Debug + launch.json
    const zestDebugger = (pkg.contributes.debuggers || []).find((d) => d.type === "zest");
    assert.ok(zestDebugger, "contributes.debuggers must declare type 'zest'");
    assert.deepEqual(zestDebugger.languages, ["zest", "zig"]);
    assert.ok(Array.isArray(zestDebugger.initialConfigurations), "initialConfigurations must be present");
    const initNames = zestDebugger.initialConfigurations.map((c) => c.name);
    assert.ok(initNames.includes("Zest: Launch (zest dap)"));
    assert.ok(initNames.includes("Zest: Debug Current Test (zest dap)"));
    for (const cfg of zestDebugger.initialConfigurations) {
      assert.equal(cfg.type, "zest");
      assert.equal(cfg.request, "launch");
      assert.ok(typeof cfg.program === "string" && cfg.program.length > 0);
    }
    assert.ok(Array.isArray(zestDebugger.configurationSnippets), "configurationSnippets must be present");
    const snippetLabels = zestDebugger.configurationSnippets.map((s) => s.label);
    assert.ok(snippetLabels.includes("Zest: Launch (zest dap)"));
    assert.ok(snippetLabels.includes("Zest: Debug Current Test (zest dap)"));
    assert.ok(zestDebugger.configurationAttributes?.launch?.properties?.program);
    assert.ok(zestDebugger.configurationAttributes?.launch?.properties?.cwd);
    assert.ok(zestDebugger.configurationAttributes?.launch?.properties?.args);
    assert.ok(zestDebugger.configurationAttributes?.launch?.properties?.stopOnEntry);

    // Snippets registered for both zest and zig without stripped gpu_kernel
    const snippetLangs = pkg.contributes.snippets.map((s) => s.language);
    assert.ok(snippetLangs.includes("zest"));
    assert.ok(snippetLangs.includes("zig"));
    assert.ok(!Object.values(snippets).some((s) => s.prefix === "gpu_kernel"));

    // Open-Core 0.4.0: no gpu keywords, semantic tokens, or scopes
    assert.ok(!pkg.keywords.includes("gpu"));
    assert.ok(!pkg.contributes.semanticTokenTypes.some((t) => t.id === "gpu"));
    assert.ok(!pkg.contributes.semanticTokenModifiers.some((m) => m.id === "gpu"));
    const scopeLangs = pkg.contributes.semanticTokenScopes.map((s) => s.language);
    assert.ok(scopeLangs.includes("zest"));
    assert.ok(scopeLangs.includes("zig"));
    for (const entry of pkg.contributes.semanticTokenScopes) {
      assert.ok(!("gpu" in entry.scopes));
      assert.ok(!("*.gpu" in entry.scopes));
    }

    // Grammar cleaned of pre-split GPU internals while preserving std.zest.gpu and TargetKind
    assert.ok(!zestGrammar.patterns.some((p) => p.include === "#zest-gpu-intrinsics"));
    assert.ok(!("zest-gpu-intrinsics" in zestGrammar.repository));
    const modRegex = new RegExp(zestGrammar.repository["zest-modules"].patterns[0].match);
    assert.ok(modRegex.test("std.zest.gpu"));
    assert.ok(modRegex.test("std.zest.uring"));
    assert.equal(modRegex.exec("std.zest.gpu.kernel")?.[0], "std.zest.gpu");
    for (const sub of [
      "kernel",
      "layout",
      "intrinsics",
      "sim_gpu",
      "vulkan",
      "kfd",
      "cuda",
      "trace",
      "schedule",
      "graph",
      "autotune",
      "cpu_exec",
    ]) {
      assert.ok(
        !zestGrammar.repository["zest-modules"].patterns[0].match.includes(sub),
        `stale GPU submodule '${sub}' should be removed from grammar`
      );
    }
    const typeRegex = new RegExp(zestGrammar.repository["zest-types"].patterns[0].match);
    assert.ok(typeRegex.test("TargetKind"));
    assert.ok(typeRegex.test("SlotMap"));
    for (const stripped of [
      "GlobalSlice",
      "ConstGlobalSlice",
      "SharedBuf",
      "PushRoot",
      "Dispatch",
      "Buffer",
      "GpuBuffer",
      "GpuArena",
      "ArenaSlice",
      "DevicePtr",
      "Device",
      "CmdBuf",
      "Pipeline",
      "PipelineDesc",
      "DispatchDims",
      "BarrierScope",
      "TimelineTicket",
      "Workgroup",
      "SimGpu",
      "LdMatrix2",
      "LdMatrix4",
      "MmaFragA",
      "MmaFragB",
      "MmaAcc4",
      "Layout",
      "Swizzle",
      "Tile",
      "DeviceCaps",
    ]) {
      assert.ok(!typeRegex.test(stripped), `stripped GPU type '${stripped}' should be removed`);
    }
  });

  it("discoverTestsInSource finds named, escaped-quote, identifier, and unnamed tests while ignoring comments and strings", () => {
    harness = createHarness();
    const { discoverTestsInSource } = harness.ext;

    const src = [
      'const std = @import("std");',
      '// test "commented out" {',
      '/// test "doc commented" {',
      'const fake_str = "test \\"inside string\\" {";',
      "const multiline =",
      '    \\\\test "inside multiline" {',
      "    \\\\more text",
      ";",
      'pub fn helper() void {',
      '    const s = "test \\"in fn\\" {";',
      '    _ = s;',
      "}",
      'test "basic addition" {',
      "    try std.testing.expectEqual(2, 1 + 1);",
      "}",
      'test "handles \\"quoted\\" names" {',
      "    try std.testing.expect(true);",
      "}",
      "test MyStructTest {",
      "    try std.testing.expect(true);",
      "}",
      "test {",
      "    try std.testing.expect(true);",
      "}",
      'test "one line" {}',
    ].join("\n");

    const found = discoverTestsInSource(src);
    assert.equal(found.length, 5);

    assert.equal(found[0].name, "basic addition");
    assert.equal(found[0].label, "basic addition");
    assert.equal(found[0].filterName, "basic addition");
    assert.equal(found[0].line, 12);
    assert.equal(found[0].startCol, 0);
    assert.ok(found[0].endCol > found[0].startCol);

    assert.equal(found[1].name, 'handles "quoted" names');
    assert.equal(found[1].label, 'handles "quoted" names');
    assert.equal(found[1].filterName, 'handles "quoted" names');
    assert.equal(found[1].line, 15);

    assert.equal(found[2].name, "MyStructTest");
    assert.equal(found[2].label, "MyStructTest");
    assert.equal(found[2].filterName, "MyStructTest");
    assert.equal(found[2].line, 18);

    assert.equal(found[3].label, "test (line 22)");
    assert.equal(found[3].filterName, null);
    assert.equal(found[3].line, 21);

    assert.equal(found[4].name, "one line");
    assert.equal(found[4].filterName, "one line");
    assert.equal(found[4].line, 24);
  });

  it("registers TestController, skips .zon files, populates gutter ranges, updates live, and disposes cleanly", async () => {
    const zestPath = "/tmp/zest-workspace/src/math.zest";
    const zonPath = "/tmp/zest-workspace/build.zig.zon";
    const docZest = {
      languageId: "zest",
      uri: { scheme: "file", fsPath: zestPath },
      getText: () => 'test "add" {\n}\n\ntest {\n}\n',
    };
    const docZon = {
      languageId: "zig",
      uri: { scheme: "file", fsPath: zonPath },
      getText: () => 'test "should not appear" {}\n',
    };

    harness = createHarness({
      textDocuments: [docZest, docZon],
    });
    await harness.ext.activate(harness.context);

    assert.equal(harness.testControllers.length, 1);
    const controller = harness.testControllers[0];
    assert.equal(controller.id, "zestTests");
    assert.equal(controller.label, "Zest Tests");
    assert.equal(controller.profiles.length, 2);
    assert.equal(controller.profiles[0].kind, harness.mockVscode.TestRunProfileKind.Run);
    assert.equal(controller.profiles[0].isDefault, true);
    assert.equal(controller.profiles[1].kind, harness.mockVscode.TestRunProfileKind.Debug);
    assert.equal(controller.profiles[1].isDefault, true);

    // Only math.zest appears; build.zig.zon is excluded.
    assert.equal(controller.items.size, 1);
    const fileItem = [...controller.items][0][1];
    assert.equal(fileItem.uri.fsPath, zestPath);
    assert.equal(fileItem.children.size, 2);

    const children = [...fileItem.children].map(([, item]) => item);
    assert.equal(children[0].label, "add");
    assert.equal(children[0].range.start.line, 0);
    assert.equal(children[0].range.start.character, 0);
    assert.equal(children[1].label, "test (line 4)");
    assert.equal(children[1].range.start.line, 3);

    // Live edit replaces discovered tests.
    harness.emitDocChange({
      document: {
        languageId: "zest",
        uri: { scheme: "file", fsPath: zestPath },
        getText: () => 'test "sub" {\n}\n',
      },
    });
    assert.equal(fileItem.children.size, 1);
    const updatedChild = [...fileItem.children][0][1];
    assert.equal(updatedChild.label, "sub");

    // Removing all tests removes the file item from the sidebar.
    harness.emitDocChange({
      document: {
        languageId: "zest",
        uri: { scheme: "file", fsPath: zestPath },
        getText: () => "pub fn add(a: i32, b: i32) i32 { return a + b; }\n",
      },
    });
    assert.equal(controller.items.size, 0);

    // Disposing context.subscriptions disposes controller and watcher.
    for (const sub of harness.context.subscriptions) {
      if (sub && typeof sub.dispose === "function") sub.dispose();
    }
    assert.equal(controller.disposed, true);
    assert.equal(harness.watchers.length, 1);
    assert.equal(harness.watchers[0].disposed, true);
  });

  it("TestController skips gracefully when vscode.tests is unavailable", async () => {
    harness = createHarness({ disableTests: true });
    await assert.doesNotReject(async () => {
      await harness.ext.activate(harness.context);
    });
    assert.equal(harness.testControllers.length, 0);
  });

  it("runs a single test via --test-filter and marks passed with duration", async () => {
    const filePath = "/tmp/zest-workspace/src/math.zest";
    harness = createHarness({
      textDocuments: [
        {
          languageId: "zest",
          uri: { scheme: "file", fsPath: filePath },
          getText: () => 'test "add works" {\n}\ntest "sub works" {\n}\n',
        },
      ],
      onExecFile(_cmd, _args, _opts, cb) {
        cb(null, "All 1 tests passed.\n", "");
      },
    });
    await harness.ext.activate(harness.context);

    const controller = harness.testControllers[0];
    const fileItem = [...controller.items][0][1];
    const targetTest = [...fileItem.children].map(([, i]) => i).find((i) => i.label === "add works");
    const token = {
      isCancellationRequested: false,
      onCancellationRequested: () => ({ dispose() {} }),
    };

    await controller.profiles[0].runHandler({ include: [targetTest], exclude: [] }, token);

    assert.equal(harness.execCalls.length, 1);
    assert.deepEqual(harness.execCalls[0].args, ["test", filePath, "--test-filter", "add works"]);
    const run = controller.runs[0];
    assert.equal(run.ended, true);
    const passedEvt = run.events.find((e) => e.type === "passed");
    assert.ok(passedEvt, "expected passed event");
    assert.equal(passedEvt.item, targetTest);
    assert.equal(typeof passedEvt.duration, "number");
    assert.ok(passedEvt.duration >= 0);
    assert.ok(run.output.join("").includes("All 1 tests passed.\r\n"));
  });

  it("marks failing test as failed with TestMessage, location, and CRLF output", async () => {
    const filePath = "/tmp/zest-workspace/src/fail.zest";
    const stderr = [
      "1/1 fail.zest.test.boom...FAIL (TestUnexpectedResult)",
      `${filePath}:2:5: 0x1020 in test.boom (test)`,
      "0 passed; 0 skipped; 1 failed.",
      "",
    ].join("\n");

    harness = createHarness({
      textDocuments: [
        {
          languageId: "zest",
          uri: { scheme: "file", fsPath: filePath },
          getText: () => 'test "boom" {\n    try expect(false);\n}\n',
        },
      ],
      onExecFile(_cmd, _args, _opts, cb) {
        cb(Object.assign(new Error("exit 1"), { code: 1 }), "", stderr);
      },
    });
    await harness.ext.activate(harness.context);

    const controller = harness.testControllers[0];
    const fileItem = [...controller.items][0][1];
    const testItem = [...fileItem.children][0][1];
    const token = {
      isCancellationRequested: false,
      onCancellationRequested: () => ({ dispose() {} }),
    };

    await controller.profiles[0].runHandler({ include: [testItem], exclude: [] }, token);

    const run = controller.runs[0];
    assert.equal(run.ended, true);
    const failedEvt = run.events.find((e) => e.type === "failed");
    assert.ok(failedEvt, "expected failed event");
    assert.equal(failedEvt.item, testItem);
    assert.ok(failedEvt.message instanceof harness.mockVscode.TestMessage);
    assert.match(failedEvt.message.message, /TestUnexpectedResult/);
    assert.ok(failedEvt.message.location, "expected diagnostic location");
    assert.equal(failedEvt.message.location.uri.fsPath, filePath);
    assert.equal(failedEvt.message.location.range.line, 1);
    assert.equal(failedEvt.message.location.range.character, 4);
    assert.ok(run.output.join("").includes("\r\n"), "expected CRLF output for Test Results");
    assert.ok(!run.output.join("").includes("\r\r\n"), "must not double CRLF");
  });

  it("falls back to `zest build test` when standalone test fails with missing build.zig module", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-fallback-"));
    const srcDir = path.join(tmpBase, "src");
    const filePath = path.join(srcDir, "main.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(path.join(tmpBase, "build.zig"), "// build\n");
    fs.writeFileSync(filePath, 'test "uses pkg" {\n}\n');

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: filePath },
            getText: () => 'test "uses pkg" {\n}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          if (args[0] === "test") {
            cb(
              Object.assign(new Error("exit 1"), { code: 1 }),
              "",
              `${filePath}:1:20: error: no module named 'my_pkg' available within module 'test'\n`
            );
            return;
          }
          cb(null, "All 2 tests passed.\n", "");
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      const fileItem = [...controller.items][0][1];
      const testItem = [...fileItem.children][0][1];
      const token = {
        isCancellationRequested: false,
        onCancellationRequested: () => ({ dispose() {} }),
      };

      await controller.profiles[0].runHandler({ include: [testItem], exclude: [] }, token);

      assert.equal(harness.execCalls.length, 2);
      assert.deepEqual(harness.execCalls[0].args, ["test", filePath, "--test-filter", "uses pkg"]);
      assert.deepEqual(harness.execCalls[1].args, ["build", "test"]);
      assert.equal(harness.execCalls[1].opts.cwd, tmpBase);

      const run = controller.runs[0];
      assert.equal(run.ended, true);
      assert.ok(run.events.some((e) => e.type === "passed" && e.item === testItem));
      assert.ok(run.output.join("").includes("zest build test"));
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("cancelling a test run aborts the active child process cleanly and skips fallback", async () => {
    const filePath = "/tmp/zest-workspace/src/slow.zest";
    let pendingCb = null;
    let cancelListener = null;

    harness = createHarness({
      textDocuments: [
        {
          languageId: "zest",
          uri: { scheme: "file", fsPath: filePath },
          getText: () => 'test "slow" {\n}\n',
        },
      ],
      onExecFile(_cmd, _args, _opts, cb) {
        pendingCb = cb;
      },
    });
    await harness.ext.activate(harness.context);

    const controller = harness.testControllers[0];
    const fileItem = [...controller.items][0][1];
    const testItem = [...fileItem.children][0][1];
    const token = {
      isCancellationRequested: false,
      onCancellationRequested(cb) {
        cancelListener = cb;
        return { dispose() {} };
      },
    };

    const runPromise = controller.profiles[0].runHandler({ include: [testItem], exclude: [] }, token);
    assert.equal(harness.execCalls.length, 1);

    token.isCancellationRequested = true;
    cancelListener();
    assert.equal(harness.execCalls[0].aborted, true);

    pendingCb(Object.assign(new Error("aborted"), { name: "AbortError" }), "", "");
    await runPromise;

    assert.equal(harness.execCalls.length, 1);
    const run = controller.runs[0];
    assert.equal(run.ended, true);
    assert.ok(run.events.some((e) => e.type === "skipped" && e.item === testItem));
    assert.ok(!run.events.some((e) => e.type === "failed"));
  });

  it("discoverTestsInSource handles CRLF, char literals, escaped backslashes, unicode escapes, empty names, and next-line braces", () => {
    harness = createHarness();
    const { discoverTestsInSource } = harness.ext;

    const src = [
      "const open_brace = '{';",
      "const close_brace = '}';",
      "const quote = '\\'';",
      "const slash = '\\\\';",
      'test "trailing slash \\\\" {',
      "}",
      'test "emoji \\u{1f600}" {',
      "}",
      'test "" {',
      "}",
      'test "next line brace"',
      "{",
      "}",
      "test",
      "// comment between test and brace",
      "{",
      "}",
      "pub const Inner = struct {",
      '    // skipped comment test "x" {}',
      "};",
    ].join("\r\n");

    const found = discoverTestsInSource(src);
    assert.equal(found.length, 5);
    assert.equal(found[0].name, "trailing slash \\");
    assert.equal(found[0].filterName, "trailing slash \\");
    assert.equal(found[1].name, "emoji 😀");
    assert.equal(found[1].filterName, "emoji 😀");
    assert.equal(found[2].label, 'test "" (line 9)');
    assert.equal(found[2].filterName, null);
    assert.equal(found[3].name, "next line brace");
    assert.equal(found[3].line, 10);
    assert.equal(found[4].label, "test (line 14)");
    assert.equal(found[4].filterName, null);
    assert.equal(found[4].line, 13);
  });

  it("whole-file run handles partial failures, skips, compiler errors, and avoids double transitions when unmatched", async () => {
    const filePath = "/tmp/zest-workspace/src/suite.zest";
    const doc = {
      languageId: "zest",
      uri: { scheme: "file", fsPath: filePath },
      getText: () => 'test "pass_me" {}\ntest "fail_me" {}\ntest "skip_me" {}\n',
    };

    // 1. Partial failure + skip
    harness = createHarness({
      textDocuments: [doc],
      onExecFile(_cmd, _args, _opts, cb) {
        cb(
          Object.assign(new Error("exit 1"), { code: 1 }),
          "",
          [
            "1/3 suite.test.pass_me...OK",
            "2/3 suite.test.fail_me...FAIL (error.Boom)",
            `${filePath}:2:1: 0x1000 in test.fail_me (test)`,
            "3/3 suite.test.skip_me...SKIP",
          ].join("\n")
        );
      },
    });
    await harness.ext.activate(harness.context);

    const controller = harness.testControllers[0];
    const fileItem = [...controller.items][0][1];
    const children = [...fileItem.children].map(([, c]) => c);
    const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

    await controller.profiles[0].runHandler({ include: [fileItem], exclude: [] }, token);
    let run = controller.runs[0];
    assert.deepEqual(harness.execCalls[0].args, ["test", filePath]);
    assert.ok(run.events.some((e) => e.type === "passed" && e.item === children[0]));
    assert.ok(run.events.some((e) => e.type === "failed" && e.item === children[1]));
    assert.ok(run.events.some((e) => e.type === "skipped" && e.item === children[2]));
    assert.ok(run.events.some((e) => e.type === "failed" && e.item === fileItem));
    await harness.ext.deactivate();
    harness.restore();

    // 2. Unmatched failure (e.g. unnamed test_0) must NOT emit passed before failed on any child
    harness = createHarness({
      textDocuments: [doc],
      onExecFile(_cmd, _args, _opts, cb) {
        cb(
          Object.assign(new Error("exit 1"), { code: 1 }),
          "",
          `1/1 suite.test_0...FAIL (error.Unexpected)\n${filePath}:1:1: 0x2000 in test_0 (test)\n`
        );
      },
    });
    await harness.ext.activate(harness.context);
    const ctrl2 = harness.testControllers[0];
    const file2 = [...ctrl2.items][0][1];
    const kids2 = [...file2.children].map(([, c]) => c);
    await ctrl2.profiles[0].runHandler({ include: [file2], exclude: [] }, token);
    run = ctrl2.runs[0];
    for (const child of kids2) {
      assert.ok(!run.events.some((e) => e.type === "passed" && e.item === child));
      assert.ok(run.events.some((e) => e.type === "failed" && e.item === child));
    }
    assert.ok(run.events.some((e) => e.type === "failed" && e.item === file2));
    await harness.ext.deactivate();
    harness.restore();

    // 3. Compiler error only (no FAIL lines) marks file and children failed with error location
    harness = createHarness({
      textDocuments: [doc],
      onExecFile(_cmd, _args, _opts, cb) {
        cb(
          Object.assign(new Error("exit 1"), { code: 1 }),
          "",
          `${filePath}:1:5: error: expected type 'i32', found 'bool'\n`
        );
      },
    });
    await harness.ext.activate(harness.context);
    const ctrl3 = harness.testControllers[0];
    const file3 = [...ctrl3.items][0][1];
    await ctrl3.profiles[0].runHandler({ include: [file3], exclude: [] }, token);
    run = ctrl3.runs[0];
    const failEvt = run.events.find((e) => e.type === "failed" && e.item === file3);
    assert.ok(failEvt);
    assert.match(failEvt.message.message, /expected type 'i32'/);
    assert.equal(failEvt.message.location?.range.line, 0);
    assert.equal(failEvt.message.location?.range.character, 4);
  });

  it("honors Run All, deduplication, and request.exclude in both parent and child directions", async () => {
    const fileA = "/tmp/zest-workspace/src/a.zest";
    const fileB = "/tmp/zest-workspace/src/b.zest";
    harness = createHarness({
      textDocuments: [
        { languageId: "zest", uri: { scheme: "file", fsPath: fileA }, getText: () => 'test "a1" {}\ntest "a2" {}\n' },
        { languageId: "zest", uri: { scheme: "file", fsPath: fileB }, getText: () => 'test "b1" {}\n' },
      ],
      onExecFile(_cmd, _args, _opts, cb) {
        cb(null, "ok\n", "");
      },
    });
    await harness.ext.activate(harness.context);

    const controller = harness.testControllers[0];
    const items = [...controller.items].map(([, f]) => f);
    const itemA = items.find((i) => i.uri.fsPath === fileA);
    const itemB = items.find((i) => i.uri.fsPath === fileB);
    const [a1, a2] = [...itemA.children].map(([, c]) => c);
    const [b1] = [...itemB.children].map(([, c]) => c);
    const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

    // 1. Run All with excluded file B runs only file A
    await controller.profiles[0].runHandler({ include: undefined, exclude: [itemB] }, token);
    assert.equal(harness.execCalls.length, 1);
    assert.deepEqual(harness.execCalls[0].args, ["test", fileA]);

    // 2. Include file A and exclude child a1 -> expands to --test-filter a2 only
    await controller.profiles[0].runHandler({ include: [itemA], exclude: [a1] }, token);
    assert.equal(harness.execCalls.length, 2);
    assert.deepEqual(harness.execCalls[1].args, ["test", fileA, "--test-filter", "a2"]);

    // 3. Include child b1 while excluding parent file B -> skips b1 entirely
    await controller.profiles[0].runHandler({ include: [b1], exclude: [itemB] }, token);
    assert.equal(harness.execCalls.length, 2);

    // 4. Include both parent file A and child a1 -> deduplicated into one whole-file run
    await controller.profiles[0].runHandler({ include: [itemA, a1], exclude: [] }, token);
    assert.equal(harness.execCalls.length, 3);
    assert.deepEqual(harness.execCalls[2].args, ["test", fileA]);
  });

  it("discoverWorkspaceTests prefers open buffers, ignores excluded dirs, prunes stale items, and watcher preserves open buffers", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-discover-"));
    const srcDir = path.join(tmpBase, "src");
    const cacheDir = path.join(tmpBase, ".zig-cache");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(cacheDir, { recursive: true });

    const openFile = path.join(srcDir, "open.zest");
    const closedFile = path.join(srcDir, "closed.zest");
    const staleFile = path.join(srcDir, "stale.zest");
    const cachedFile = path.join(cacheDir, "gen.zig");
    fs.writeFileSync(openFile, 'test "disk_version" {}\n');
    fs.writeFileSync(closedFile, 'test "from_disk" {}\n');
    fs.writeFileSync(cachedFile, 'test "should_ignore" {}\n');

    let findFilesList = [
      { scheme: "file", fsPath: openFile },
      { scheme: "file", fsPath: closedFile },
      { scheme: "file", fsPath: cachedFile },
    ];
    let seenExclude = null;

    try {
      const openDoc = {
        languageId: "zest",
        uri: { scheme: "file", fsPath: openFile },
        getText: () => 'test "unsaved_edit" {}\n',
      };
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        textDocuments: [openDoc],
        findFiles(_glob, exclude) {
          seenExclude = exclude;
          return findFilesList;
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      await controller.resolveHandler(undefined);

      assert.match(seenExclude, /\.zig-cache/);
      assert.equal(controller.items.size, 2);
      const openItem = controller.items.get(`file:${openFile}`);
      const closedItem = controller.items.get(`file:${closedFile}`);
      assert.ok(openItem && closedItem);
      assert.equal([...openItem.children][0][1].label, "unsaved_edit");
      assert.equal([...closedItem.children][0][1].label, "from_disk");

      // Watcher change on an open file must NOT overwrite unsaved buffer.
      harness.watchers[0].emitChange({ scheme: "file", fsPath: openFile });
      await new Promise((r) => setTimeout(r, 20));
      assert.equal([...openItem.children][0][1].label, "unsaved_edit");

      // Watcher create inside .zig-cache must be ignored.
      harness.watchers[0].emitCreate({ scheme: "file", fsPath: cachedFile });
      await new Promise((r) => setTimeout(r, 20));
      assert.equal(controller.items.get(`file:${cachedFile}`), undefined);

      // Closing open doc reverts sidebar back to disk contents.
      harness.emitDocClose(openDoc);
      await new Promise((r) => setTimeout(r, 20));
      assert.equal([...controller.items.get(`file:${openFile}`).children][0][1].label, "disk_version");

      // Refresh prunes deleted files absent from findFiles and open editors.
      findFilesList = [{ scheme: "file", fsPath: openFile }];
      harness.mockVscode.workspace.textDocuments.length = 0;
      await controller.refreshHandler();
      assert.equal(controller.items.size, 1);
      assert.equal(controller.items.get(`file:${closedFile}`), undefined);
      assert.equal(controller.items.get(`file:${staleFile}`), undefined);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("build.zig fallback avoids misattributing other-file failures and skips cleanly when cancelled during retry", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-fb-fail-"));
    const srcDir = path.join(tmpBase, "src");
    const targetFile = path.join(srcDir, "target.zest");
    const otherFile = path.join(srcDir, "other.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(path.join(tmpBase, "build.zig"), "// build\n");
    fs.writeFileSync(targetFile, 'test "shared" {}\n');
    fs.writeFileSync(otherFile, 'test "shared" {}\n');

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: targetFile },
            getText: () => 'test "shared" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          if (args[0] === "test") {
            cb(
              Object.assign(new Error("exit 1"), { code: 1 }),
              "",
              `${targetFile}:1:1: error: no module named 'dep' available within module 'test'\n`
            );
            return;
          }
          cb(
            Object.assign(new Error("exit 1"), { code: 1 }),
            "",
            `1/2 other.test.shared...FAIL (error.OtherFileBug)\n${otherFile}:5:1: 0x3000 in test.shared (test)\n`
          );
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      const fileItem = [...controller.items][0][1];
      const testItem = [...fileItem.children][0][1];
      const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

      await controller.profiles[0].runHandler({ include: [testItem], exclude: [] }, token);

      const run = controller.runs[0];
      const failEvt = run.events.find((e) => e.type === "failed" && e.item === testItem);
      assert.ok(failEvt);
      assert.match(failEvt.message.message, /zest build test/);
      assert.match(failEvt.message.message, /OtherFileBug/);
      await harness.ext.deactivate();
      harness.restore();

      // Cancellation between primary failure and fallback prevents spawning `zest build test`.
      let cancelCb = null;
      const token2 = {
        isCancellationRequested: false,
        onCancellationRequested(cb) {
          cancelCb = cb;
          return { dispose() {} };
        },
      };
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: targetFile },
            getText: () => 'test "shared" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          if (args[0] === "test") {
            token2.isCancellationRequested = true;
            if (cancelCb) cancelCb();
            cb(
              Object.assign(new Error("exit 1"), { code: 1 }),
              "",
              `${targetFile}:1:1: error: no module named 'dep' available within module 'test'\n`
            );
            return;
          }
          cb(null, "should not run\n", "");
        },
      });
      await harness.ext.activate(harness.context);
      const ctrl2 = harness.testControllers[0];
      const test2 = [...[...ctrl2.items][0][1].children][0][1];
      await ctrl2.profiles[0].runHandler({ include: [test2], exclude: [] }, token2);
      assert.equal(harness.execCalls.length, 1);
      assert.ok(ctrl2.runs[0].events.some((e) => e.type === "skipped" && e.item === test2));
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("discovers tests inside a workspace rooted under .tmp while still excluding nested .zig-cache", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-dot-tmp-"));
    const wsRoot = path.join(tmpBase, ".tmp", "my-zest-app");
    const srcDir = path.join(wsRoot, "src");
    const cacheDir = path.join(wsRoot, ".zig-cache");
    const appFile = path.join(srcDir, "main.zest");
    const cacheFile = path.join(cacheDir, "cached.zig");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.mkdirSync(cacheDir, { recursive: true });
    fs.writeFileSync(appFile, 'test "runs inside dot tmp workspace" {}\n');
    fs.writeFileSync(cacheFile, 'test "must stay excluded" {}\n');

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: wsRoot } }],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: appFile },
            getText: () => 'test "runs inside dot tmp workspace" {}\n',
          },
        ],
        findFiles() {
          return [
            { scheme: "file", fsPath: appFile },
            { scheme: "file", fsPath: cacheFile },
          ];
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      await controller.resolveHandler(undefined);

      assert.equal(controller.items.size, 1);
      assert.ok(controller.items.get(`file:${appFile}`));
      assert.equal(controller.items.get(`file:${cacheFile}`), undefined);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("registers Debug profile only when TestRunProfileKind.Debug is available, registers zest DAP factory, and resolves debugger type", async () => {
    // Missing Debug kind -> only Run profile registered
    harness = createHarness({ testRunProfileKind: { Run: 1 } });
    await harness.ext.activate(harness.context);
    assert.equal(harness.testControllers[0].profiles.length, 1);

    // Built-in "zest" DebugAdapterDescriptorFactory spawns `<zest.path> dap`
    const zestFactory = harness.debugAdapterFactories.get("zest");
    assert.ok(zestFactory);
    harness.settings["zest.path"] = "/custom/bin/zest";
    const desc = zestFactory.createDebugAdapterDescriptor();
    assert.equal(desc.command, "/custom/bin/zest");
    assert.deepEqual(desc.args, ["dap"]);
    await harness.ext.deactivate();
    harness.restore();

    // Auto-detect on all 4 Tier-1 platforms defaults straight to built-in "zest" with ZERO external extensions
    harness = createHarness({ installedExtensions: [] });
    await harness.ext.activate(harness.context);
    assert.equal(harness.ext.resolveDebuggerType("linux", "x64"), "zest");
    assert.equal(harness.ext.resolveDebuggerType("linux", "arm64"), "zest");
    assert.equal(harness.ext.resolveDebuggerType("darwin", "arm64"), "zest");
    assert.equal(harness.ext.resolveDebuggerType("win32", "x64"), "zest");

    // Explicit overrides beat auto-detection on any platform
    harness.settings["zest.debug.type"] = "cppdbg";
    assert.equal(harness.ext.resolveDebuggerType("linux", "x64"), "cppdbg");
    assert.equal(harness.ext.resolveDebuggerType("win32", "x64"), "cppdbg");
    harness.settings["zest.debug.type"] = "lldb";
    assert.equal(harness.ext.resolveDebuggerType("linux", "x64"), "lldb");
    assert.equal(harness.ext.resolveDebuggerType("darwin", "arm64"), "lldb");
    harness.settings["zest.debug.type"] = "zest";
    assert.equal(harness.ext.resolveDebuggerType("freebsd", "x64"), "zest");
    await harness.ext.deactivate();
    harness.restore();

    // Non-Tier-1 platforms auto-detect CodeLLDB over cpptools as explicit fallback
    harness = createHarness({
      installedExtensions: ["vadimcn.vscode-lldb", "ms-vscode.cpptools"],
    });
    await harness.ext.activate(harness.context);
    assert.equal(harness.ext.resolveDebuggerType("darwin", "x64"), "lldb");
    assert.equal(harness.ext.resolveDebuggerType("freebsd", "x64"), "lldb");
    await harness.ext.deactivate();
    harness.restore();

    // Non-Tier-1 platforms fall back to cpptools when CodeLLDB is absent
    harness = createHarness({
      installedExtensions: ["ms-vscode.cpptools"],
    });
    await harness.ext.activate(harness.context);
    assert.equal(harness.ext.resolveDebuggerType("darwin", "x64"), "cppdbg");
    await harness.ext.deactivate();
    harness.restore();

    // Non-Tier-1 platform with neither installed -> returns null and shows helpful error
    harness = createHarness({ installedExtensions: [] });
    await harness.ext.activate(harness.context);
    assert.equal(harness.ext.resolveDebuggerType("freebsd", "x64"), null);
    assert.equal(harness.errorMessages.length, 1);
    assert.match(harness.errorMessages[0].msg, /vadimcn\.vscode-lldb/);
    assert.match(harness.errorMessages[0].msg, /ms-vscode\.cpptools/);
  });

  it("debugs a single test using built-in 'zest' DAP on Linux x64 with zero external extensions", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-dbg-zest-"));
    const srcDir = path.join(tmpBase, "src");
    const filePath = path.join(srcDir, "math.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(filePath, 'test "add works" {}\n');
    let emittedBin = null;

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        settings: { "zest.debug.type": "zest" },
        installedExtensions: [],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: filePath },
            getText: () => 'test "add works" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          const emitArg = args.find((a) => a.startsWith("-femit-bin="));
          assert.ok(emitArg, "expected -femit-bin= flag");
          emittedBin = emitArg.slice("-femit-bin=".length);
          fs.writeFileSync(emittedBin, "fake-bin");
          cb(null, "", "");
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      const debugProfile = controller.profiles.find(
        (p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug
      );
      const testItem = [...[...controller.items][0][1].children][0][1];
      const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

      await debugProfile.runHandler({ include: [testItem], exclude: [] }, token);

      assert.equal(harness.debugSessions.length, 1);
      const dbg = harness.debugSessions[0];
      assert.equal(dbg.config.type, "zest");
      assert.equal(dbg.config.request, "launch");
      assert.equal(dbg.config.name, "Debug Zest Test: add works");
      assert.equal(dbg.config.program, emittedBin);
      assert.equal(dbg.config.cwd, tmpBase);
      assert.deepEqual(dbg.config.args, []);

      harness.emitTerminateDebugSession({ configuration: dbg.config });
      assert.equal(fs.existsSync(emittedBin), false);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("debugs a single test by compiling into workspace .zig-cache (never /tmp), launching debugger, and cleaning up on terminate", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-dbg-"));
    const srcDir = path.join(tmpBase, "src");
    const filePath = path.join(srcDir, "math.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(filePath, 'test "add works" {}\n');
    let emittedBin = null;

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        settings: { "zest.debug.type": "lldb" },
        installedExtensions: ["vadimcn.vscode-lldb"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: filePath },
            getText: () => 'test "add works" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          const emitArg = args.find((a) => a.startsWith("-femit-bin="));
          assert.ok(emitArg, "expected -femit-bin= flag");
          emittedBin = emitArg.slice("-femit-bin=".length);
          fs.writeFileSync(emittedBin, "fake-bin");
          cb(null, "", "");
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      const debugProfile = controller.profiles.find(
        (p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug
      );
      assert.ok(debugProfile);
      const testItem = [...[...controller.items][0][1].children][0][1];
      const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

      await debugProfile.runHandler({ include: [testItem], exclude: [] }, token);

      assert.equal(harness.execCalls.length, 1);
      const args = harness.execCalls[0].args;
      assert.equal(args[0], "test");
      assert.equal(args[1], filePath);
      assert.ok(args.includes("--test-no-exec"));
      const filterIdx = args.indexOf("--test-filter");
      assert.ok(filterIdx >= 0 && args[filterIdx + 1] === "add works");
      assert.ok(emittedBin.startsWith(path.join(tmpBase, ".zig-cache", "zest-debug-tests")));
      assert.equal(fs.existsSync(emittedBin), true);

      assert.equal(harness.debugSessions.length, 1);
      const dbg = harness.debugSessions[0];
      assert.equal(dbg.config.type, "lldb");
      assert.equal(dbg.config.request, "launch");
      assert.equal(dbg.config.name, "Debug Zest Test: add works");
      assert.equal(dbg.config.program, emittedBin);
      assert.equal(dbg.config.cwd, tmpBase);

      // Binary is removed when debug session terminates.
      harness.emitTerminateDebugSession({ configuration: dbg.config });
      assert.equal(fs.existsSync(emittedBin), false);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("debugs a build.zig-dependent file by retrying with --dep / -Mroot / -M<mod> and launches cppdbg", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-dbg-mod-"));
    const srcDir = path.join(tmpBase, "src");
    const filePath = path.join(srcDir, "main.zest");
    const modPath = path.join(srcDir, "init_timing.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(
      path.join(tmpBase, "build.zig"),
      [
        'const std = @import("std");',
        "pub fn build(b: *std.Build) void {",
        '    _ = b.addModule("init_timing", .{',
        '        .root_source_file = b.path("src/init_timing.zest"),',
        "    });",
        "}",
      ].join("\n")
    );
    fs.writeFileSync(filePath, 'test "timing works" {}\n');
    fs.writeFileSync(modPath, "pub const x = 1;\n");
    let emittedBin = null;

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        settings: { "zest.debug.type": "cppdbg" },
        installedExtensions: ["ms-vscode.cpptools"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: filePath },
            getText: () => 'test "timing works" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          if (!args.includes("--dep")) {
            cb(
              Object.assign(new Error("exit 1"), { code: 1 }),
              "",
              `${filePath}:1:1: error: no module named 'init_timing' available within module 'test'\n`
            );
            return;
          }
          const emitArg = args.find((a) => a.startsWith("-femit-bin="));
          emittedBin = emitArg.slice("-femit-bin=".length);
          fs.writeFileSync(emittedBin, "fake-bin");
          cb(null, "", "");
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      const debugProfile = controller.profiles.find(
        (p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug
      );
      const testItem = [...[...controller.items][0][1].children][0][1];
      const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

      await debugProfile.runHandler({ include: [testItem], exclude: [] }, token);

      assert.equal(harness.execCalls.length, 2);
      const retryArgs = harness.execCalls[1].args;
      assert.ok(retryArgs.includes("--test-no-exec"));
      assert.ok(retryArgs.includes("--dep"));
      assert.equal(retryArgs[retryArgs.indexOf("--dep") + 1], "init_timing");
      assert.ok(retryArgs.includes(`-Mroot=${filePath}`));
      assert.ok(retryArgs.includes(`-Minit_timing=${modPath}`));
      assert.equal(harness.execCalls[1].opts.cwd, tmpBase);

      assert.equal(harness.debugSessions.length, 1);
      const dbg = harness.debugSessions[0];
      assert.equal(dbg.config.type, "cppdbg");
      assert.equal(dbg.config.MIMode, process.platform === "darwin" ? "lldb" : "gdb");
      assert.equal(dbg.config.program, emittedBin);

      harness.emitTerminateDebugSession({ configuration: dbg.config });
      assert.equal(fs.existsSync(emittedBin), false);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("marks test failed, cleans up partial binary, and does not launch debugger on compile failure", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-dbg-err-"));
    const srcDir = path.join(tmpBase, "src");
    const filePath = path.join(srcDir, "broken.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(filePath, 'test "broken" {}\n');
    let emittedBin = null;

    try {
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        installedExtensions: ["vadimcn.vscode-lldb"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: filePath },
            getText: () => 'test "broken" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          const emitArg = args.find((a) => a.startsWith("-femit-bin="));
          emittedBin = emitArg.slice("-femit-bin=".length);
          fs.writeFileSync(emittedBin, "partial");
          cb(
            Object.assign(new Error("exit 1"), { code: 1 }),
            "",
            `${filePath}:1:3: error: undeclared identifier 'nope'\n`
          );
        },
      });
      await harness.ext.activate(harness.context);

      const controller = harness.testControllers[0];
      const debugProfile = controller.profiles.find(
        (p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug
      );
      const testItem = [...[...controller.items][0][1].children][0][1];
      const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

      await debugProfile.runHandler({ include: [testItem], exclude: [] }, token);

      assert.equal(harness.debugSessions.length, 0);
      assert.equal(fs.existsSync(emittedBin), false);
      const run = controller.runs[0];
      assert.equal(run.ended, true);
      const failEvt = run.events.find((e) => e.type === "failed" && e.item === testItem);
      assert.ok(failEvt);
      assert.match(failEvt.message.message, /undeclared identifier 'nope'/);
      assert.equal(failEvt.message.location?.range.line, 0);
      assert.equal(failEvt.message.location?.range.character, 2);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("findBuildZigModules handles comments, char literals, multiline strings, nested root_source_file, reserved names, and inter-module deps", () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-mods-"));
    try {
      fs.writeFileSync(
        path.join(tmpBase, "build.zig"),
        [
          'const std = @import("std");',
          "const quote = '\"';",
          'const fake_multiline =',
          '    \\\\_ = b.addModule("multiline_fake", .{ .root_source_file = b.path("src/fake.zest") });',
          ";",
          '// _ = b.addModule("commented_fake", .{ .root_source_file = b.path("src/c.zest") });',
          'fn my_addModule(name: []const u8, opts: anytype) void { _ = name; _ = opts; }',
          '_ = my_addModule("not_a_mod", .{ .root_source_file = b.path("src/nope.zest") });',
          "pub fn build(b: *std.Build) void {",
          '    _ = b.addModule("root", .{ .root_source_file = b.path("src/r.zest") });',
          '    _ = b.addModule("builtin", .{ .root_source_file = b.path("src/b.zest") });',
          '    _ = b.addModule("std", .{ .root_source_file = b.path("src/s.zest") });',
          '    const core = b.addModule("core", .{',
          '        .root_source_file = b.path("src/core.zest"),',
          "    });",
          '    _ = b.addModule("app_lib", .{',
          "        .imports = &.{",
          '            .{ .name = "core", .module = b.createModule(.{ .root_source_file = b.path("src/wrong_nested.zest") }) },',
          "        },",
          '        .root_source_file = b.path("src/app_lib.zest"),',
          "    });",
          "    _ = core;",
          "}",
        ].join("\n")
      );

      harness = createHarness();
      const mods = harness.ext.findBuildZigModules(tmpBase);
      assert.deepEqual(
        mods.map((m) => ({ name: m.name, relPath: m.relPath, deps: m.deps })),
        [
          { name: "core", relPath: "src/core.zest", deps: [] },
          { name: "app_lib", relPath: "src/app_lib.zest", deps: ["core"] },
        ]
      );

      // build.zest takes precedence over build.zig and supports direct string literal .root_source_file
      fs.writeFileSync(
        path.join(tmpBase, "build.zest"),
        [
          'const std = @import("std");',
          "pub fn build(b: *std.zest.Build) void {",
          '    _ = b.addModule("zest_core", .{ .root_source_file = "src/root.zest" });',
          "}",
        ].join("\n")
      );
      const zestMods = harness.ext.findBuildZigModules(tmpBase);
      assert.deepEqual(
        zestMods.map((m) => ({ name: m.name, relPath: m.relPath, deps: m.deps })),
        [{ name: "zest_core", relPath: "src/root.zest", deps: [] }]
      );
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });

  it("Debug Test excludes self-module on retry, handles whole-file runs, startDebugging failures/throws, missing debugger, mkdir errors, and deactivate race", async () => {
    const tmpBase = fs.mkdtempSync(path.join(os.tmpdir(), "zest-vscode-dbg-edge-"));
    const srcDir = path.join(tmpBase, "src");
    const selfFile = path.join(srcDir, "self_mod.zest");
    const helperFile = path.join(srcDir, "helper.zest");
    fs.mkdirSync(srcDir, { recursive: true });
    fs.writeFileSync(
      path.join(tmpBase, "build.zig"),
      [
        'const std = @import("std");',
        "pub fn build(b: *std.Build) void {",
        '    _ = b.addModule("self_mod", .{ .root_source_file = b.path("src/self_mod.zest") });',
        '    _ = b.addModule("helper", .{ .root_source_file = b.path("src/helper.zest") });',
        "}",
      ].join("\n")
    );
    fs.writeFileSync(selfFile, 'test "t1" {}\ntest "t2" {}\n');
    fs.writeFileSync(helperFile, "pub const v = 1;\n");

    const token = { isCancellationRequested: false, onCancellationRequested: () => ({ dispose() {} }) };

    try {
      // 1. Self-module excluded on retry + whole-file omits --test-filter + startDebugging returning false marks ALL activeItems failed and cleans binary
      let emittedBin = null;
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        installedExtensions: ["vadimcn.vscode-lldb"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: selfFile },
            getText: () => 'test "t1" {}\ntest "t2" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          if (!args.includes("--dep")) {
            cb(
              Object.assign(new Error("exit 1"), { code: 1 }),
              "",
              `${selfFile}:1:1: error: no module named 'helper' available within module 'test'\n`
            );
            return;
          }
          emittedBin = args.find((a) => a.startsWith("-femit-bin=")).slice("-femit-bin=".length);
          fs.writeFileSync(emittedBin, "bin");
          cb(null, "", "");
        },
        onStartDebugging: async () => false,
      });
      await harness.ext.activate(harness.context);
      let ctrl = harness.testControllers[0];
      let dbgProfile = ctrl.profiles.find((p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug);
      let fileItem = [...ctrl.items][0][1];
      let children = [...fileItem.children].map(([, c]) => c);

      await dbgProfile.runHandler({ include: [fileItem], exclude: [] }, token);
      const retryArgs = harness.execCalls[1].args;
      assert.ok(!retryArgs.includes("--test-filter"));
      assert.ok(retryArgs.includes("-Mhelper=" + helperFile));
      assert.ok(!retryArgs.includes("-Mself_mod=" + selfFile));
      assert.equal(fs.existsSync(emittedBin), false);
      let run = ctrl.runs[0];
      assert.ok(run.events.some((e) => e.type === "failed" && e.item === fileItem));
      for (const ch of children) {
        assert.ok(run.events.some((e) => e.type === "failed" && e.item === ch));
      }
      await harness.ext.deactivate();
      harness.restore();

      // 2. startDebugging throwing marks failed and cleans binary
      emittedBin = null;
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        installedExtensions: ["vadimcn.vscode-lldb"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: selfFile },
            getText: () => 'test "t1" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          emittedBin = args.find((a) => a.startsWith("-femit-bin=")).slice("-femit-bin=".length);
          fs.writeFileSync(emittedBin, "bin");
          cb(null, "", "");
        },
        onStartDebugging: async () => {
          throw new Error("lldb crashed");
        },
      });
      await harness.ext.activate(harness.context);
      ctrl = harness.testControllers[0];
      dbgProfile = ctrl.profiles.find((p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug);
      let t1 = [...[...ctrl.items][0][1].children][0][1];
      await dbgProfile.runHandler({ include: [t1], exclude: [] }, token);
      assert.equal(fs.existsSync(emittedBin), false);
      assert.match(ctrl.runs[0].events.find((e) => e.type === "failed").message.message, /lldb crashed/);
      await harness.ext.deactivate();
      harness.restore();

      // 3. deactivate() racing with successful compile removes binary and does NOT launch debugger
      emittedBin = null;
      let finishCompile = null;
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: tmpBase } }],
        installedExtensions: ["vadimcn.vscode-lldb"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: selfFile },
            getText: () => 'test "t1" {}\n',
          },
        ],
        onExecFile(_cmd, args, _opts, cb) {
          emittedBin = args.find((a) => a.startsWith("-femit-bin=")).slice("-femit-bin=".length);
          finishCompile = () => {
            fs.writeFileSync(emittedBin, "bin");
            cb(null, "", "");
          };
        },
      });
      await harness.ext.activate(harness.context);
      ctrl = harness.testControllers[0];
      dbgProfile = ctrl.profiles.find((p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug);
      t1 = [...[...ctrl.items][0][1].children][0][1];
      const dbgPromise = dbgProfile.runHandler({ include: [t1], exclude: [] }, token);
      const deactPromise = harness.ext.deactivate();
      finishCompile();
      await Promise.all([dbgPromise, deactPromise]);
      assert.equal(harness.debugSessions.length, 0);
      assert.equal(fs.existsSync(emittedBin), false);
      harness.restore();

      // 4. Missing debugger extension (when debug API unavailable or platform lacks built-in zest dap) marks failed without spawning compiler
      const origPlatform = process.platform;
      Object.defineProperty(process, "platform", { value: "freebsd", configurable: true });
      try {
        harness = createHarness({
          workspaceFolders: [{ uri: { fsPath: tmpBase } }],
          installedExtensions: [],
          textDocuments: [
            {
              languageId: "zest",
              uri: { scheme: "file", fsPath: selfFile },
              getText: () => 'test "t1" {}\n',
            },
          ],
        });
        await harness.ext.activate(harness.context);
        ctrl = harness.testControllers[0];
        dbgProfile = ctrl.profiles.find((p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug);
        t1 = [...[...ctrl.items][0][1].children][0][1];
        await dbgProfile.runHandler({ include: [t1], exclude: [] }, token);
        assert.equal(harness.execCalls.length, 0);
        assert.ok(ctrl.runs[0].events.some((e) => e.type === "failed" && e.item === t1));
        await harness.ext.deactivate();
        harness.restore();
      } finally {
        Object.defineProperty(process, "platform", { value: origPlatform, configurable: true });
      }

      // 5. Blocked .zig-cache (mkdirSync failure) marks failed cleanly instead of rejecting unhandled
      const blockedWs = path.join(tmpBase, "blocked-ws");
      const blockedFile = path.join(blockedWs, "main.zest");
      fs.mkdirSync(blockedWs, { recursive: true });
      fs.writeFileSync(path.join(blockedWs, ".zig-cache"), "file-blocking-dir");
      fs.writeFileSync(blockedFile, 'test "t1" {}\n');
      harness = createHarness({
        workspaceFolders: [{ uri: { fsPath: blockedWs } }],
        installedExtensions: ["vadimcn.vscode-lldb"],
        textDocuments: [
          {
            languageId: "zest",
            uri: { scheme: "file", fsPath: blockedFile },
            getText: () => 'test "t1" {}\n',
          },
        ],
      });
      await harness.ext.activate(harness.context);
      ctrl = harness.testControllers[0];
      dbgProfile = ctrl.profiles.find((p) => p.kind === harness.mockVscode.TestRunProfileKind.Debug);
      t1 = [...[...ctrl.items][0][1].children][0][1];
      await assert.doesNotReject(() => dbgProfile.runHandler({ include: [t1], exclude: [] }, token));
      assert.ok(ctrl.runs[0].events.some((e) => e.type === "failed" && e.item === t1));
      assert.equal(ctrl.runs[0].ended, true);
    } finally {
      fs.rmSync(tmpBase, { recursive: true, force: true });
    }
  });
});
