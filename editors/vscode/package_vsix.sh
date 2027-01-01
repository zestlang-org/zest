#!/usr/bin/env bash
# Validate and package the Zest VS Code extension into a `.vsix` bundle.
#
# Usage:
#   ./package_vsix.sh                  # Validate, install prod deps if needed, build zest-lang-<version>.vsix
#   ./package_vsix.sh --check-only     # Run syntax, JSON, LICENSE, --out, and unit tests without running vsce
#   ./package_vsix.sh --out dist.vsix  # Package to a custom output path (relative to caller's cwd or absolute)
set -euo pipefail

# Capture caller's working directory before switching into the extension directory
# so relative `--out` paths resolve against where the user invoked this script.
CALLER_PWD="$PWD"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Resolves `--out` against the caller's working directory while preserving
# absolute paths verbatim for both `vsce --out` and the final install summary.
resolve_out_path() {
  local raw="$1"
  local caller_pwd="$2"
  if [[ "$raw" == /* ]]; then
    printf '%s\n' "$raw"
  else
    node -e 'const path = require("path"); process.stdout.write(path.resolve(process.argv[1], process.argv[2]));' "$caller_pwd" "$raw"
  fi
}

CHECK_ONLY=0
OUT_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --out)
      if [[ $# -lt 2 ]]; then
        echo "error: --out requires a file path" >&2
        exit 2
      fi
      OUT_PATH="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      exit 2
      ;;
  esac
done

command -v node >/dev/null 2>&1 || { echo "error: node is required" >&2; exit 1; }

echo "[zest-vscode] Checking LICENSE file for non-interactive vsce packaging..."
if [[ ! -f "${SCRIPT_DIR}/LICENSE" ]]; then
  echo "error: ${SCRIPT_DIR}/LICENSE is missing (vsce package requires a LICENSE file)" >&2
  exit 1
fi

echo "[zest-vscode] Validating JSON manifests and grammars..."
node -e '
const fs = require("fs");
for (const file of [
  "package.json",
  "language-configuration.json",
  "syntaxes/zest.tmLanguage.json",
  "syntaxes/zig.tmLanguage.json",
  "syntaxes/zest-zon.tmLanguage.json",
  "snippets/zest.json",
]) {
  JSON.parse(fs.readFileSync(file, "utf8"));
}
const pkg = JSON.parse(fs.readFileSync("package.json", "utf8"));
if (!pkg.icon || !fs.existsSync(pkg.icon)) {
  throw new Error(`Missing extension icon file: ${pkg.icon}`);
}
const seenScopes = new Set();
for (const g of pkg.contributes.grammars) {
  if (!fs.existsSync(g.path)) {
    throw new Error(`Missing grammar file: ${g.path}`);
  }
  if (seenScopes.has(g.scopeName)) {
    throw new Error(`Duplicate grammar scopeName: ${g.scopeName}`);
  }
  seenScopes.add(g.scopeName);
}
for (const s of pkg.contributes.snippets) {
  if (!fs.existsSync(s.path)) {
    throw new Error(`Missing snippets file: ${s.path}`);
  }
}
for (const lang of pkg.contributes.languages) {
  if (lang.configuration && !fs.existsSync(lang.configuration)) {
    throw new Error(`Missing language configuration: ${lang.configuration}`);
  }
}
'

echo "[zest-vscode] Syntax-checking extension.js..."
node --check extension.js

echo "[zest-vscode] Verifying --out path resolution (relative & absolute)..."
REL_CHECK="$(resolve_out_path "dist/zest.vsix" "/tmp/zest-caller")"
if [[ "$REL_CHECK" != "/tmp/zest-caller/dist/zest.vsix" ]]; then
  echo "error: relative --out resolution failed (got '${REL_CHECK}')" >&2
  exit 1
fi
PARENT_CHECK="$(resolve_out_path "../out/zest.vsix" "/tmp/zest-caller/sub")"
if [[ "$PARENT_CHECK" != "/tmp/zest-caller/out/zest.vsix" ]]; then
  echo "error: parent-relative --out resolution failed (got '${PARENT_CHECK}')" >&2
  exit 1
fi
ABS_CHECK="$(resolve_out_path "/var/tmp/custom/zest.vsix" "/tmp/zest-caller")"
if [[ "$ABS_CHECK" != "/var/tmp/custom/zest.vsix" ]]; then
  echo "error: absolute --out resolution failed (got '${ABS_CHECK}')" >&2
  exit 1
fi

echo "[zest-vscode] Running extension unit tests..."
node --test test/extension.test.js

VERSION="$(node -p 'require("./package.json").version')"
if [[ -z "$OUT_PATH" ]]; then
  RESOLVED_OUT="${SCRIPT_DIR}/zest-lang-${VERSION}.vsix"
else
  RESOLVED_OUT="$(resolve_out_path "$OUT_PATH" "$CALLER_PWD")"
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "[zest-vscode] All checks passed (--check-only; target: ${RESOLVED_OUT})."
  exit 0
fi

command -v npm >/dev/null 2>&1 || { echo "error: npm is required to package .vsix" >&2; exit 1; }

if [[ ! -d node_modules ]]; then
  echo "[zest-vscode] Installing runtime dependencies..."
  if [[ -f package-lock.json ]]; then
    npm ci --omit=dev
  else
    npm install --omit=dev
  fi
fi

echo "[zest-vscode] Packaging ${RESOLVED_OUT} via @vscode/vsce..."
npx --yes @vscode/vsce package --out "$RESOLVED_OUT"

echo ""
echo "Packaged: ${RESOLVED_OUT}"
echo "Install with:"
echo "  code --install-extension \"${RESOLVED_OUT}\""
