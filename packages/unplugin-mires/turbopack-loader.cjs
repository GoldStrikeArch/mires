"use strict";

const fs = require("node:fs");
const { createRequire } = require("node:module");
const os = require("node:os");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const MIRES_CLI_PLATFORM_PACKAGES = Object.freeze([
  { platform: "darwin", arch: "arm64", pkg: "@mires/cli-darwin-arm64", binRelPath: "bin/cargo-mires" },
  { platform: "darwin", arch: "x64", pkg: "@mires/cli-darwin-x64", binRelPath: "bin/cargo-mires" },
  { platform: "linux", arch: "arm64", libc: "glibc", pkg: "@mires/cli-linux-arm64-gnu", binRelPath: "bin/cargo-mires" },
  { platform: "linux", arch: "x64", libc: "glibc", pkg: "@mires/cli-linux-x64-gnu", binRelPath: "bin/cargo-mires" },
  { platform: "win32", arch: "arm64", pkg: "@mires/cli-win32-arm64-msvc", binRelPath: "bin/cargo-mires.exe" },
  { platform: "win32", arch: "x64", pkg: "@mires/cli-win32-x64-msvc", binRelPath: "bin/cargo-mires.exe" },
]);
const MIRES_CLI_SHIM_PATH_RE = /(?:^|\/)@mires\/cli\/bin\/cargo-mires\.m?js$/i;
const MIRES_CLI_SHIM_CONTENT_RE = /@mires[\\/]cli[\\/]bin[\\/]cargo-mires\.m?js/i;

const SENTINEL_PREFIX_RE = /^\/\/\s*mires-turbopack-sentinel:(\{.*\})/;
const PARTS_SPECIFIER_RE = /^\.\/(?:[^/]+\.)?parts\/.+\.(?:m?js)$/;
const IGNORED_SCAN_DIRS = new Set(["target", "node_modules", ".git", ".next"]);
const ANSI_ESCAPE_RE = /\x1B\[[0-9;?]*[ -/]*[@-~]/g;
const RUST_ERROR_LINE_RE = /^error(?:\[([A-Za-z0-9_-]+)\])?:\s*(.+)$/;
const RUST_SPAN_ARROW_RE = /^-->\s+(.+?:\d+(?::\d+)?)\s*$/;
const DIAGNOSTIC_BOUNDARY_RE = /^(?:error|warning|note|help)(?:\[[^\]]+\])?:/i;
const GENERIC_CARGO_ERROR_RE =
  /^error:\s*(?:could not compile\b|aborting due to\b|`cargo(?:\s+rustc)?`\s+failed\b|build failed\b|process didn't exit successfully\b)/i;

function stripAnsiEscapes(text) {
  return text.replace(ANSI_ESCAPE_RE, "");
}

function extractRustErrorHeadline(detail) {
  if (typeof detail !== "string" || detail.trim().length === 0) {
    return null;
  }
  const lines = detail.split(/\r?\n/);
  let fallback = null;
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = stripAnsiEscapes(lines[i]).trim();
    if (!RUST_ERROR_LINE_RE.test(trimmed)) {
      continue;
    }
    let loc = null;
    for (let j = i + 1; j < Math.min(lines.length, i + 4); j += 1) {
      const next = stripAnsiEscapes(lines[j]).trim();
      if (next.length === 0 || DIAGNOSTIC_BOUNDARY_RE.test(next)) {
        break;
      }
      const spanMatch = RUST_SPAN_ARROW_RE.exec(next);
      if (spanMatch) {
        loc = spanMatch[1].trim();
        break;
      }
    }
    const candidate = loc && !trimmed.includes(loc) ? `${trimmed} (${loc})` : trimmed;
    if (!GENERIC_CARGO_ERROR_RE.test(trimmed)) {
      return candidate;
    }
    if (fallback === null) {
      fallback = candidate;
    }
  }
  return fallback;
}

const CLI_USE_CLIENT_DEFAULT_MISMATCH_RE =
  /(?:unknown|unexpected)\s+(?:option|argument|flag)[^\n]*--use-client-default/i;

function formatCliVersionMismatchHint(detail) {
  const clean = stripAnsiEscapes(detail);
  if (!CLI_USE_CLIENT_DEFAULT_MISMATCH_RE.test(clean)) {
    return null;
  }
  return (
    "hint: your installed `cargo-mires` CLI is older than `unplugin-mires` and does not support `--use-client-default`. " +
    "Upgrade `cargo-mires` to match `unplugin-mires` (for example `npm i -D @mires/cli@latest && npx cargo-mires setup`, " +
    "`cargo binstall cargo-mires && cargo mires setup`, or re-run the Mires installer)."
  );
}

function formatTurbopackBuildError(exitDesc, detail) {
  const trimmed = typeof detail === "string" ? detail.trim() : "";
  const prefix = `mires-turbopack-loader: build failed (${exitDesc})`;
  if (!trimmed) {
    return prefix;
  }
  const mismatchHint = formatCliVersionMismatchHint(trimmed);
  const hintSuffix = mismatchHint ? `\n\n${mismatchHint}` : "";
  const headline = extractRustErrorHeadline(trimmed);
  const firstLine = stripAnsiEscapes(trimmed.split(/\r?\n/, 1)[0] ?? "").trim();
  if (headline && headline !== firstLine) {
    return `${prefix}:\n${headline}\n\n${trimmed}${hintSuffix}`;
  }
  return `${prefix}:\n${trimmed}${hintSuffix}`;
}
const LOCK_POLL_MS = 25;
const LOCK_MAX_WAIT_MS = 120000;
const LOCK_STALE_MS = 180000;
const SLEEP_VIEW =
  typeof SharedArrayBuffer === "function" ? new Int32Array(new SharedArrayBuffer(4)) : null;

const inMemoryBuildCache = new Map();
const warnedOutOfRootDeps = new Set();

function sleepSync(ms) {
  if (SLEEP_VIEW) {
    Atomics.wait(SLEEP_VIEW, 0, 0, ms);
    return;
  }
  const end = Date.now() + ms;
  while (Date.now() < end) {
    // fallback busy wait only when SharedArrayBuffer is unavailable
  }
}

function isProcessAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) {
    return false;
  }
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return Boolean(err && err.code === "EPERM");
  }
}

function tryClearStaleLock(lockFile) {
  let st;
  try {
    st = fs.statSync(lockFile);
  } catch {
    return;
  }
  let stale = Date.now() - st.mtimeMs > LOCK_STALE_MS;
  if (!stale) {
    try {
      const parsed = JSON.parse(fs.readFileSync(lockFile, "utf8"));
      if (parsed && Number.isInteger(parsed.pid) && parsed.pid !== process.pid && !isProcessAlive(parsed.pid)) {
        stale = true;
      }
    } catch {
      // Lock file may still be mid-write by another worker; rely on age timeout.
    }
  }
  if (stale) {
    try {
      fs.rmSync(lockFile, { force: true });
    } catch {
      // another worker may have already removed it
    }
  }
}

// Serialize concurrent Turbopack loader worker processes sharing one crate output directory so
// a second worker cannot truncate `.mjs` / `.mjs.map` artifacts while the first reads them,
// and waiting workers immediately reuse the freshly written cache without duplicate Cargo runs.
function withBuildLock(cacheFile, fn) {
  if (typeof cacheFile !== "string" || cacheFile.length === 0) {
    return fn();
  }
  const lockFile = `${cacheFile}.lock`;
  try {
    fs.mkdirSync(path.dirname(lockFile), { recursive: true });
  } catch {
    return fn();
  }

  let acquired = false;
  const deadline = Date.now() + LOCK_MAX_WAIT_MS;
  while (Date.now() < deadline) {
    try {
      const fd = fs.openSync(lockFile, "wx");
      try {
        fs.writeSync(fd, JSON.stringify({ pid: process.pid, ts: Date.now() }));
      } finally {
        fs.closeSync(fd);
      }
      acquired = true;
      break;
    } catch (err) {
      if (!err || err.code !== "EEXIST") {
        break;
      }
      tryClearStaleLock(lockFile);
      sleepSync(LOCK_POLL_MS);
    }
  }

  try {
    return fn();
  } finally {
    if (acquired) {
      try {
        fs.rmSync(lockFile, { force: true });
      } catch {
        // non-fatal
      }
    }
  }
}

function canonicalPath(targetPath, cache = null) {
  const abs = path.resolve(targetPath);
  if (cache && cache.has(abs)) {
    return cache.get(abs);
  }
  let resolved = abs;
  try {
    resolved = fs.realpathSync(abs);
  } catch {
    const tail = [];
    let cur = abs;
    while (true) {
      const parent = path.dirname(cur);
      if (parent === cur) {
        break;
      }
      tail.push(path.basename(cur));
      cur = parent;
      try {
        const realAncestor = fs.realpathSync(cur);
        resolved = path.join(realAncestor, ...tail.reverse());
        break;
      } catch {
        // continue walking up
      }
    }
  }
  if (cache) {
    cache.set(abs, resolved);
  }
  return resolved;
}

function isPathInsideOrEqualDir(parentDir, targetPath, cache = null) {
  const resolvedParent = canonicalPath(parentDir, cache);
  const resolvedTarget = canonicalPath(targetPath, cache);
  const rel = path.relative(resolvedParent, resolvedTarget);
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel));
}

function commonAncestorDir(paths, cache = null) {
  if (!Array.isArray(paths) || paths.length === 0) {
    return null;
  }
  const canonicals = paths.map((p) => canonicalPath(p, cache));
  const firstParsed = path.parse(canonicals[0]);
  const root = firstParsed.root;
  const rootLower = root.toLowerCase();
  let prefix = canonicals[0].slice(root.length).split(path.sep).filter(Boolean);

  for (let i = 1; i < canonicals.length; i += 1) {
    const parsed = path.parse(canonicals[i]);
    if (parsed.root.toLowerCase() !== rootLower) {
      return null;
    }
    const segs = canonicals[i].slice(parsed.root.length).split(path.sep).filter(Boolean);
    let shared = 0;
    const limit = Math.min(prefix.length, segs.length);
    while (shared < limit && prefix[shared] === segs[shared]) {
      shared += 1;
    }
    prefix = prefix.slice(0, shared);
  }

  return prefix.length > 0 ? path.join(root, ...prefix) : root;
}

function isExistingFile(filePath) {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function isExistingDirectory(dirPath) {
  try {
    return fs.statSync(dirPath).isDirectory();
  } catch {
    return false;
  }
}

function hasPackageJsonWorkspaces(dirPath) {
  const pkgPath = path.join(dirPath, "package.json");
  if (!isExistingFile(pkgPath)) {
    return false;
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
    if (!parsed || typeof parsed !== "object") {
      return false;
    }
    if (Array.isArray(parsed.workspaces)) {
      return parsed.workspaces.some(
        (entry) => typeof entry === "string" && entry.trim().length > 0
      );
    }
    if (
      parsed.workspaces &&
      typeof parsed.workspaces === "object" &&
      Array.isArray(parsed.workspaces.packages)
    ) {
      return parsed.workspaces.packages.some(
        (entry) => typeof entry === "string" && entry.trim().length > 0
      );
    }
  } catch {
    // ignore malformed package.json
  }
  return false;
}

function isJsWorkspaceRootWithDeps(dirPath) {
  const hasWorkspaceManifest =
    isExistingFile(path.join(dirPath, "pnpm-workspace.yaml")) || hasPackageJsonWorkspaces(dirPath);
  if (!hasWorkspaceManifest) {
    return false;
  }
  return (
    isExistingDirectory(path.join(dirPath, "node_modules")) ||
    isExistingFile(path.join(dirPath, ".pnp.cjs")) ||
    isExistingFile(path.join(dirPath, ".pnp.mjs"))
  );
}

function collectNextResolutionAnchors(startDir, cache = null) {
  const anchors = [];
  let cur = canonicalPath(startDir, cache);
  let nextHostDir = null;
  let workspaceRoot = null;
  while (true) {
    if (!nextHostDir && isExistingDirectory(path.join(cur, "node_modules", "next"))) {
      nextHostDir = cur;
    }
    if (!workspaceRoot && isJsWorkspaceRootWithDeps(cur)) {
      workspaceRoot = cur;
    }
    if (nextHostDir && workspaceRoot) {
      break;
    }
    const parent = path.dirname(cur);
    if (parent === cur) {
      break;
    }
    cur = parent;
  }
  if (nextHostDir) {
    anchors.push(nextHostDir);
  }
  if (workspaceRoot && !anchors.includes(workspaceRoot)) {
    anchors.push(workspaceRoot);
  }
  return anchors;
}

function isSafeSuggestedTurbopackRoot(candidateDir, baseRoot, cache = null) {
  const candidate = canonicalPath(candidateDir, cache);
  const base = canonicalPath(baseRoot, cache);
  if (candidate === base || !isPathInsideOrEqualDir(candidate, base, cache)) {
    return false;
  }
  if (path.dirname(candidate) === candidate) {
    return false;
  }
  try {
    const rawHome = os.homedir();
    if (rawHome && isPathInsideOrEqualDir(candidate, canonicalPath(rawHome, cache), cache)) {
      return false;
    }
  } catch {
    // ignore unavailable homedir
  }
  try {
    const rawTmp = os.tmpdir();
    if (rawTmp && isPathInsideOrEqualDir(candidate, canonicalPath(rawTmp, cache), cache)) {
      return false;
    }
  } catch {
    // ignore unavailable tmpdir
  }
  if (process.platform !== "win32") {
    const posixTmp = canonicalPath("/tmp", cache);
    if (isPathInsideOrEqualDir(candidate, posixTmp, cache)) {
      return false;
    }
  }
  return true;
}

function resolveFrom(baseDir, targetPath) {
  return path.isAbsolute(targetPath)
    ? path.normalize(targetPath)
    : path.resolve(baseDir, targetPath);
}

function stripSourceMappingUrl(code) {
  const trimmed = code.replace(/[\r\n]+$/, "");
  const lastNewline = trimmed.lastIndexOf("\n");
  const lastLine = lastNewline === -1 ? trimmed : trimmed.slice(lastNewline + 1);
  if (/^\/\/[#@]\s*sourceMappingURL=.+$/.test(lastLine)) {
    if (lastNewline === -1) {
      return "";
    }
    return `${trimmed.slice(0, lastNewline).replace(/\r$/, "")}\n`;
  }
  return code;
}

const REACT_DOM_SERVER_EXPORTS = new Set([
  "preconnect",
  "preload",
  "preloadModule",
  "preinit",
  "preinitModule",
  "prefetchDNS",
]);

function isReactServerImport(specifier) {
  return (
    specifier === "react-dom/server" ||
    specifier.startsWith("react-dom/server/") ||
    specifier.startsWith("react-dom/server.")
  );
}

function isReactClientImport(specifier) {
  return (
    !isReactServerImport(specifier) &&
    (specifier === "react" ||
      specifier.startsWith("react/") ||
      specifier === "react-dom" ||
      specifier === "react-dom/client")
  );
}

function hasNonServerReactDomImport(code) {
  if (typeof code !== "string" || !code.includes("react-dom")) {
    return false;
  }
  const len = code.length;
  let i = 0;
  let prevNonTriviaChar = "";
  const isIdentStart = (ch) =>
    (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_" || ch === "$";
  const isIdentPart = (ch) => isIdentStart(ch) || (ch >= "0" && ch <= "9");

  const skipTrivia = () => {
    while (i < len) {
      const ch = code[i];
      if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n" || ch === "\uFEFF") {
        i += 1;
        continue;
      }
      if (ch === "/" && i + 1 < len && code[i + 1] === "/") {
        i += 2;
        while (i < len && code[i] !== "\n" && code[i] !== "\r") i += 1;
        continue;
      }
      if (ch === "/" && i + 1 < len && code[i + 1] === "*") {
        i += 2;
        while (i + 1 < len && !(code[i] === "*" && code[i + 1] === "/")) i += 1;
        i = Math.min(len, i + 2);
        continue;
      }
      break;
    }
  };

  const readStringLiteral = () => {
    const quote = code[i];
    i += 1;
    let value = "";
    while (i < len) {
      const ch = code[i];
      if (ch === "\\") {
        if (i + 1 < len) {
          value += code[i + 1];
          i += 2;
        } else {
          i = len;
        }
        continue;
      }
      if (ch === quote) {
        i += 1;
        return value;
      }
      value += ch;
      i += 1;
    }
    return null;
  };

  const readIdent = () => {
    if (i >= len || !isIdentStart(code[i])) return null;
    const start = i;
    i += 1;
    while (i < len && isIdentPart(code[i])) i += 1;
    return code.slice(start, i);
  };

  while (i < len) {
    skipTrivia();
    if (i >= len) break;
    const ch = code[i];
    if (ch === '"' || ch === "'") {
      readStringLiteral();
      prevNonTriviaChar = '"';
      continue;
    }
    if (ch === "`") {
      i += 1;
      while (i < len) {
        if (code[i] === "\\") {
          i += 2;
          continue;
        }
        if (code[i] === "`") {
          i += 1;
          break;
        }
        i += 1;
      }
      prevNonTriviaChar = "`";
      continue;
    }
    if (isIdentStart(ch)) {
      const word = readIdent();
      if ((word === "import" || word === "export") && prevNonTriviaChar !== ".") {
        skipTrivia();
        if (word === "import" && i < len && (code[i] === '"' || code[i] === "'")) {
          const lit = readStringLiteral();
          if (lit === "react-dom") return true;
          prevNonTriviaChar = '"';
          continue;
        }
        if (word === "import" && i < len && code[i] === "{") {
          i += 1;
          const names = [];
          let validNamed = true;
          while (i < len) {
            skipTrivia();
            if (i >= len) {
              validNamed = false;
              break;
            }
            if (code[i] === "}") {
              i += 1;
              break;
            }
            const exported = readIdent();
            if (!exported) {
              validNamed = false;
              break;
            }
            names.push(exported);
            skipTrivia();
            if (i < len && isIdentStart(code[i])) {
              const maybeAs = readIdent();
              if (maybeAs === "as") {
                skipTrivia();
                if (!readIdent()) {
                  validNamed = false;
                  break;
                }
                skipTrivia();
              } else {
                validNamed = false;
                break;
              }
            }
            if (i < len && code[i] === ",") {
              i += 1;
            } else if (i < len && code[i] === "}") {
              i += 1;
              break;
            } else {
              validNamed = false;
              break;
            }
          }
          skipTrivia();
          if (validNamed && readIdent() === "from") {
            skipTrivia();
            if (i < len && (code[i] === '"' || code[i] === "'")) {
              const lit = readStringLiteral();
              if (
                lit === "react-dom" &&
                (names.length === 0 || names.some((n) => !REACT_DOM_SERVER_EXPORTS.has(n)))
              ) {
                return true;
              }
              prevNonTriviaChar = '"';
              continue;
            }
          }
        }
        let stmtBraces = 0;
        let seenFrom = false;
        while (i < len) {
          skipTrivia();
          if (i >= len) break;
          const sc = code[i];
          if (sc === ";" || sc === "\n") {
            i += 1;
            break;
          }
          if (sc === "{") {
            stmtBraces += 1;
            seenFrom = false;
            i += 1;
            continue;
          }
          if (sc === "}") {
            stmtBraces = Math.max(0, stmtBraces - 1);
            seenFrom = false;
            i += 1;
            continue;
          }
          if (sc === '"' || sc === "'") {
            const lit = readStringLiteral();
            if (seenFrom && stmtBraces === 0 && lit === "react-dom") {
              return true;
            }
            seenFrom = false;
            continue;
          }
          if (isIdentStart(sc)) {
            const sw = readIdent();
            if (stmtBraces === 0 && sw === "from") {
              seenFrom = true;
              continue;
            }
            if (
              word === "export" &&
              stmtBraces === 0 &&
              (sw === "function" ||
                sw === "class" ||
                sw === "const" ||
                sw === "let" ||
                sw === "var" ||
                sw === "default" ||
                sw === "async")
            ) {
              break;
            }
            seenFrom = false;
            continue;
          }
          if (sc === "(" || sc === "=") break;
          i += 1;
        }
        prevNonTriviaChar = "a";
        continue;
      }
      prevNonTriviaChar = "a";
      continue;
    }
    prevNonTriviaChar = ch;
    i += 1;
  }
  return false;
}

function stripLeadingCommentsAndWhitespace(code) {
  let i = 0;
  const len = code.length;
  while (i < len) {
    const ch = code[i];
    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n" || ch === "\uFEFF") {
      i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && code[i + 1] === "/") {
      i += 2;
      while (i < len && code[i] !== "\n" && code[i] !== "\r") {
        i += 1;
      }
      continue;
    }
    if (ch === "/" && i + 1 < len && code[i + 1] === "*") {
      i += 2;
      while (i + 1 < len && !(code[i] === "*" && code[i + 1] === "/")) {
        i += 1;
      }
      i = i + 1 < len ? i + 2 : len;
      continue;
    }
    break;
  }
  return code.slice(i);
}

function hasLeadingDirective(code, directive) {
  const trimmed = stripLeadingCommentsAndWhitespace(code);
  return trimmed.startsWith(`"${directive}"`) || trimmed.startsWith(`'${directive}'`);
}

function scanModuleImportSpecifiers(code) {
  const occurrences = [];
  if (typeof code !== "string" || code.length === 0) {
    return occurrences;
  }
  const len = code.length;
  let i = 0;
  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;

  const skipTrivia = () => {
    while (i < len) {
      const ch = code[i];
      if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n" || ch === "\uFEFF") {
        i += 1;
        continue;
      }
      if (ch === "/" && i + 1 < len && code[i + 1] === "/") {
        i += 2;
        while (i < len && code[i] !== "\n" && code[i] !== "\r") {
          i += 1;
        }
        continue;
      }
      if (ch === "/" && i + 1 < len && code[i + 1] === "*") {
        i += 2;
        while (i + 1 < len && !(code[i] === "*" && code[i + 1] === "/")) {
          i += 1;
        }
        i = i + 1 < len ? i + 2 : len;
        continue;
      }
      break;
    }
  };

  const readStringLiteral = () => {
    const start = i;
    const quote = code[i];
    if (quote !== '"' && quote !== "'") {
      return null;
    }
    i += 1;
    let out = "";
    while (i < len) {
      const ch = code[i];
      if (ch === "\\") {
        if (i + 1 < len) {
          out += code[i + 1];
          i += 2;
          continue;
        }
        break;
      }
      if (ch === quote) {
        i += 1;
        return { value: out, start, end: i };
      }
      if (ch === "\n" || ch === "\r") {
        break;
      }
      out += ch;
      i += 1;
    }
    return null;
  };

  const isIdentStart = (ch) => {
    const c = ch.charCodeAt(0);
    return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95 || c === 36;
  };

  const isIdentPart = (ch) => {
    const c = ch.charCodeAt(0);
    return (
      (c >= 65 && c <= 90) ||
      (c >= 97 && c <= 122) ||
      (c >= 48 && c <= 57) ||
      c === 95 ||
      c === 36
    );
  };

  const templateBraceStack = [];
  const scanTemplateTail = () => {
    while (i < len) {
      const ch = code[i];
      if (ch === "\\") {
        i += 2;
        continue;
      }
      if (ch === "`") {
        i += 1;
        return;
      }
      if (ch === "$" && i + 1 < len && code[i + 1] === "{") {
        i += 2;
        templateBraceStack.push(braceDepth);
        braceDepth += 1;
        return;
      }
      i += 1;
    }
  };

  let prevNonTriviaChar = "";
  while (i < len) {
    skipTrivia();
    if (i >= len) {
      break;
    }
    const ch = code[i];
    if (ch === '"' || ch === "'") {
      readStringLiteral();
      prevNonTriviaChar = '"';
      continue;
    }
    if (ch === "`") {
      i += 1;
      scanTemplateTail();
      prevNonTriviaChar = templateBraceStack.length > 0 ? "{" : "`";
      continue;
    }
    if (ch === "{") {
      braceDepth += 1;
      i += 1;
      prevNonTriviaChar = ch;
      continue;
    }
    if (ch === "}") {
      braceDepth = Math.max(0, braceDepth - 1);
      i += 1;
      if (
        templateBraceStack.length > 0 &&
        braceDepth === templateBraceStack[templateBraceStack.length - 1]
      ) {
        templateBraceStack.pop();
        scanTemplateTail();
        prevNonTriviaChar = templateBraceStack.length > 0 ? "{" : "`";
        continue;
      }
      prevNonTriviaChar = ch;
      continue;
    }
    if (ch === "(") {
      parenDepth += 1;
      i += 1;
      prevNonTriviaChar = ch;
      continue;
    }
    if (ch === ")") {
      parenDepth = Math.max(0, parenDepth - 1);
      i += 1;
      prevNonTriviaChar = ch;
      continue;
    }
    if (ch === "[") {
      bracketDepth += 1;
      i += 1;
      prevNonTriviaChar = ch;
      continue;
    }
    if (ch === "]") {
      bracketDepth = Math.max(0, bracketDepth - 1);
      i += 1;
      prevNonTriviaChar = ch;
      continue;
    }

    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < len && isIdentPart(code[i])) {
        i += 1;
      }
      const word = code.slice(start, i);
      if (word === "import" && prevNonTriviaChar !== ".") {
        skipTrivia();
        if (i < len && code[i] === "(") {
          i += 1;
          parenDepth += 1;
          skipTrivia();
          if (i < len && (code[i] === '"' || code[i] === "'")) {
            const lit = readStringLiteral();
            skipTrivia();
            if (lit && lit.value && i < len && (code[i] === ")" || code[i] === ",")) {
              occurrences.push({ ...lit, dynamic: true });
            }
            prevNonTriviaChar = '"';
            continue;
          }
          prevNonTriviaChar = "(";
          continue;
        }
        if (
          braceDepth === 0 &&
          parenDepth === 0 &&
          bracketDepth === 0 &&
          i < len &&
          (code[i] === '"' || code[i] === "'")
        ) {
          const lit = readStringLiteral();
          if (lit && lit.value) {
            occurrences.push({ ...lit, dynamic: false });
          }
          prevNonTriviaChar = '"';
          continue;
        }
        if (i < len && code[i] === ".") {
          prevNonTriviaChar = "a";
          continue;
        }
      }
      if (
        braceDepth === 0 &&
        parenDepth === 0 &&
        bracketDepth === 0 &&
        prevNonTriviaChar !== "." &&
        (word === "import" || word === "export")
      ) {
        skipTrivia();
        let stmtBraces = 0;
        let seenFrom = false;
        while (i < len) {
          skipTrivia();
          if (i >= len) break;
          const sc = code[i];
          if (sc === ";" && stmtBraces === 0) {
            i += 1;
            prevNonTriviaChar = ";";
            break;
          }
          if (sc === "{") {
            stmtBraces += 1;
            i += 1;
            continue;
          }
          if (sc === "}") {
            if (stmtBraces === 0) break;
            stmtBraces -= 1;
            i += 1;
            continue;
          }
          if (sc === '"' || sc === "'") {
            const lit = readStringLiteral();
            if (seenFrom && stmtBraces === 0 && lit && lit.value) {
              occurrences.push({ ...lit, dynamic: false });
              prevNonTriviaChar = '"';
              break;
            }
            seenFrom = false;
            continue;
          }
          if (isIdentStart(sc)) {
            const ws = i;
            i += 1;
            while (i < len && isIdentPart(code[i])) i += 1;
            const sw = code.slice(ws, i);
            if (stmtBraces === 0 && sw === "from") {
              seenFrom = true;
              continue;
            }
            if (
              word === "export" &&
              stmtBraces === 0 &&
              (sw === "function" ||
                sw === "class" ||
                sw === "const" ||
                sw === "let" ||
                sw === "var" ||
                sw === "default" ||
                sw === "async")
            ) {
              prevNonTriviaChar = "a";
              break;
            }
            seenFrom = false;
            continue;
          }
          if (sc === "(" || sc === "=") {
            break;
          }
          i += 1;
        }
        continue;
      }
      prevNonTriviaChar = "a";
      continue;
    }

    prevNonTriviaChar = ch;
    i += 1;
  }

  return occurrences;
}

function extractModuleImportSpecifiers(code) {
  const specifiers = new Set();
  for (const occ of scanModuleImportSpecifiers(code)) {
    if (!occ.dynamic) {
      specifiers.add(occ.value);
    }
  }
  return specifiers;
}

function rewriteRelativeModuleSpecifiers(code, sourceDir, targetDir) {
  const absSourceDir = canonicalPath(sourceDir);
  const absTargetDir = canonicalPath(targetDir);
  if (absSourceDir === absTargetDir) {
    return code;
  }
  const occurrences = scanModuleImportSpecifiers(code).filter(
    (occ) => occ.value.startsWith("./") || occ.value.startsWith("../")
  );
  if (occurrences.length === 0) {
    return code;
  }
  let out = "";
  let cursor = 0;
  for (const occ of occurrences) {
    const resolved = path.resolve(absTargetDir, occ.value);
    let rel = path.relative(absSourceDir, resolved).split(path.sep).join("/");
    if (
      !rel.startsWith(".") &&
      !rel.startsWith("/") &&
      !path.isAbsolute(rel) &&
      !/^[A-Za-z]:\//.test(rel)
    ) {
      rel = `./${rel}`;
    }
    out += code.slice(cursor, occ.start);
    out += JSON.stringify(rel);
    cursor = occ.end;
  }
  out += code.slice(cursor);
  return out;
}

function collectImportAnalysisTransitive(code, modulePath, visited = new Set()) {
  const direct = extractModuleImportSpecifiers(code);
  const specifiers = new Set(direct);
  let hasClientImport = false;
  for (const spec of direct) {
    if (spec === "react-dom") {
      if (hasNonServerReactDomImport(code)) {
        hasClientImport = true;
      }
    } else if (isReactClientImport(spec)) {
      hasClientImport = true;
    }
  }
  if (!modulePath) {
    return { specifiers, hasClientImport };
  }
  const baseDir = path.dirname(path.resolve(modulePath));
  for (const spec of direct) {
    if (!PARTS_SPECIFIER_RE.test(spec)) {
      continue;
    }
    const baseName = path.basename(spec);
    if (baseName === "runtime.mjs" || baseName === "runtime.js") {
      continue;
    }
    const partPath = path.resolve(baseDir, spec);
    if (visited.has(partPath) || !isExistingFile(partPath)) {
      continue;
    }
    visited.add(partPath);
    try {
      const partCode = fs.readFileSync(partPath, "utf8");
      const nested = collectImportAnalysisTransitive(partCode, partPath, visited);
      for (const s of nested.specifiers) {
        specifiers.add(s);
      }
      if (nested.hasClientImport) {
        hasClientImport = true;
      }
    } catch {
      // ignore
    }
  }
  return { specifiers, hasClientImport };
}

function isSynthesizedRscClientSpecifier(spec) {
  return (
    typeof spec === "string" &&
    spec.startsWith("./") &&
    (spec.endsWith(".client.mjs") || spec.endsWith(".client.js"))
  );
}

function shouldPrependUseClient(code, useClientMode, modulePath) {
  if (!useClientMode || typeof code !== "string") {
    return false;
  }
  if (hasLeadingDirective(code, "use client") || hasLeadingDirective(code, "use server")) {
    return false;
  }
  if (useClientMode !== true && useClientMode !== "auto") {
    return false;
  }
  const { specifiers, hasClientImport } = collectImportAnalysisTransitive(code, modulePath);
  for (const spec of specifiers) {
    if (isReactServerImport(spec) || isSynthesizedRscClientSpecifier(spec)) {
      return false;
    }
  }
  if (useClientMode === true) {
    return true;
  }
  return hasClientImport;
}

function reportHasSeparateClientChunk(report, targetPath) {
  if (!report || !Array.isArray(report.chunks) || report.chunks.length === 0) {
    return false;
  }
  const resolvedTarget = targetPath ? path.resolve(targetPath) : null;
  for (const chunk of report.chunks) {
    if (!chunk || typeof chunk !== "object") {
      continue;
    }
    if (typeof chunk.name === "string" && chunk.name.toLowerCase() === "ssr") {
      continue;
    }
    if (chunk.kind === "shared" && typeof chunk.name === "string" && chunk.name.endsWith(".client")) {
      return true;
    }
    if (chunk.kind !== "shared" && typeof chunk.path === "string") {
      const resolvedChunk = path.resolve(chunk.path);
      if (resolvedTarget && resolvedChunk === resolvedTarget) {
        continue;
      }
      try {
        const chunkCode = fs.readFileSync(resolvedChunk, "utf8");
        if (
          hasLeadingDirective(chunkCode, "use client") ||
          shouldPrependUseClient(chunkCode, "auto", resolvedChunk)
        ) {
          return true;
        }
      } catch {
        // ignore unreadable chunk
      }
    }
  }
  return false;
}

function collectDirTrackedFiles(dirPath, outFiles, depth = 0) {
  if (depth > 16) {
    return;
  }
  let entries;
  try {
    entries = fs.readdirSync(dirPath, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.name.startsWith(".") && entry.name !== ".cargo") {
      continue;
    }
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      if (!IGNORED_SCAN_DIRS.has(entry.name)) {
        collectDirTrackedFiles(full, outFiles, depth + 1);
      }
    } else if (entry.isFile()) {
      if (
        entry.name.endsWith(".rs") ||
        entry.name === "Cargo.toml" ||
        entry.name === "Cargo.lock"
      ) {
        outFiles.push(full);
      }
    }
  }
}

function snapshotDepFiles(depFiles) {
  const files = {};
  const dirs = {};
  if (!Array.isArray(depFiles)) {
    return { files, dirs };
  }
  const recordFile = (filePath) => {
    const resolved = path.resolve(filePath);
    if (resolved in files) {
      return;
    }
    try {
      const st = fs.statSync(resolved);
      if (st.isFile()) {
        files[resolved] = { mtimeMs: st.mtimeMs, size: st.size };
      }
    } catch {
      files[resolved] = null;
    }
  };
  for (const dep of depFiles) {
    if (typeof dep !== "string" || dep.length === 0) {
      continue;
    }
    const resolved = path.resolve(dep);
    try {
      const st = fs.statSync(resolved);
      if (st.isDirectory()) {
        const tracked = [];
        collectDirTrackedFiles(resolved, tracked);
        dirs[resolved] = tracked;
        for (const f of tracked) {
          recordFile(f);
        }
      } else if (st.isFile()) {
        files[resolved] = { mtimeMs: st.mtimeMs, size: st.size };
      }
    } catch {
      files[resolved] = null;
    }
  }
  return { files, dirs };
}

function hasDepSnapshotChanged(snapshot) {
  if (!snapshot || typeof snapshot !== "object") {
    return true;
  }
  const files = snapshot.files || {};
  const dirs = snapshot.dirs || {};

  for (const [filePath, expected] of Object.entries(files)) {
    try {
      const st = fs.statSync(filePath);
      if (!st.isFile()) {
        return true;
      }
      if (!expected || st.mtimeMs !== expected.mtimeMs || st.size !== expected.size) {
        return true;
      }
    } catch {
      if (expected !== null) {
        return true;
      }
    }
  }

  for (const [dirPath, expectedEntries] of Object.entries(dirs)) {
    const current = [];
    collectDirTrackedFiles(dirPath, current);
    if (!Array.isArray(expectedEntries) || current.length !== expectedEntries.length) {
      return true;
    }
    for (let i = 0; i < current.length; i += 1) {
      if (current[i] !== expectedEntries[i]) {
        return true;
      }
    }
  }

  return false;
}

function parseSentinelChunk(source) {
  if (typeof source !== "string") {
    return null;
  }
  const match = SENTINEL_PREFIX_RE.exec(source.trimStart());
  if (!match) {
    return null;
  }
  try {
    const parsed = JSON.parse(match[1]);
    return parsed && typeof parsed.chunk === "string" && parsed.chunk.length > 0
      ? parsed.chunk
      : null;
  } catch {
    return null;
  }
}

function resolveTargetFromReport(report, chunkName) {
  if (chunkName) {
    const chunks = Array.isArray(report.chunks) ? report.chunks : [];
    const found = chunks.find((c) => c && c.name === chunkName);
    if (!found) {
      throw new Error(`mires-turbopack-loader: unknown chunk "${chunkName}"`);
    }
    return {
      targetPath: found.path,
      sourceMapPath: found.source_map || `${found.path}.map`,
    };
  }
  return {
    targetPath: report.program,
    sourceMapPath: report.source_map || `${report.program}.map`,
  };
}

function buildLoaderCargoArgs(opts, crateDir, profile) {
  const pkg = opts.package ?? opts.packageName;
  const emitDts = opts.emitDts ?? opts.dts;
  const args = ["build", "--message-format", "json", "--format", "esm"];

  if (opts.manifestPath) {
    args.push("--manifest-path", resolveFrom(crateDir, opts.manifestPath));
  }
  if (pkg) {
    args.push("--package", pkg);
  }
  if (opts.outDir) {
    args.push("--out-dir", resolveFrom(crateDir, opts.outDir));
  } else if (typeof pkg === "string" && pkg.trim().length > 0) {
    const pkgSegment = pkg.trim().replace(/[^A-Za-z0-9._-]+/g, "_");
    const targetBase = opts.targetDir
      ? resolveFrom(crateDir, opts.targetDir)
      : path.join(crateDir, "target");
    args.push("--out-dir", path.join(targetBase, "mires", pkgSegment));
  }
  if (profile) {
    args.push("--profile", profile);
  }
  if (emitDts === false) {
    args.push("--no-dts");
  } else {
    args.push("--dts");
  }
  if (opts.sourceMap === false) {
    args.push("--no-source-map");
  } else {
    args.push("--source-map");
  }
  if (opts.runtime) {
    args.push("--runtime", opts.runtime);
  }
  if (opts.shimModule) {
    args.push("--shim-module", opts.shimModule);
  }
  if (opts.discoverChunks) {
    args.push("--discover-chunks", opts.discoverChunks);
  }
  if (opts.sharedChunk) {
    args.push("--shared-chunk", opts.sharedChunk);
  }
  if (opts.targetDir) {
    args.push("--target-dir", resolveFrom(crateDir, opts.targetDir));
  }
  if (opts.miresRoot) {
    args.push("--mires-root", resolveFrom(crateDir, opts.miresRoot));
  }
  if (opts.allFeatures === true) {
    args.push("--all-features");
  }
  if (opts.noDefaultFeatures === true) {
    args.push("--no-default-features");
  }
  if (typeof opts.features === "string" && opts.features.trim().length > 0) {
    args.push("--features", opts.features.trim());
  } else if (Array.isArray(opts.features)) {
    for (const feat of opts.features) {
      if (typeof feat === "string" && feat.trim().length > 0) {
        args.push("--features", feat.trim());
      }
    }
  }
  const hasLib = opts.lib === true;
  const hasBin = typeof opts.bin === "string" && opts.bin.trim().length > 0;
  if (hasLib && hasBin) {
    throw new Error("mires-turbopack-loader: cannot specify both `lib` and `bin`");
  }
  if (hasLib) {
    args.push("--lib");
  } else if (hasBin) {
    args.push("--bin", opts.bin.trim());
  }
  if (Array.isArray(opts.chunks)) {
    for (const chunk of opts.chunks) {
      if (typeof chunk === "string" && chunk.trim().length > 0) {
        args.push("--chunk", chunk.trim());
      }
    }
  } else if (opts.chunks && typeof opts.chunks === "object") {
    for (const [name, entry] of Object.entries(opts.chunks)) {
      if (name.trim().length > 0 && typeof entry === "string" && entry.trim().length > 0) {
        args.push("--chunk", `${name.trim()}:${entry.trim()}`);
      }
    }
  }
  if (typeof opts.reexport === "string" && opts.reexport.trim().length > 0) {
    args.push("--reexport", opts.reexport.trim());
  } else if (Array.isArray(opts.reexport)) {
    for (const crateName of opts.reexport) {
      if (typeof crateName === "string" && crateName.trim().length > 0) {
        args.push("--reexport", crateName.trim());
      }
    }
  }
  if (typeof opts.panic === "string" && opts.panic.trim().length > 0) {
    args.push("--panic", opts.panic.trim());
  }
  if (typeof opts.panicFmt === "string" && opts.panicFmt.trim().length > 0) {
    args.push("--panic-fmt", opts.panicFmt.trim());
  }
  if (
    opts.ecmaTarget !== undefined &&
    opts.ecmaTarget !== null &&
    String(opts.ecmaTarget).trim().length > 0
  ) {
    args.push("--ecma-target", String(opts.ecmaTarget).trim());
  }
  if (opts.devEsm === true) {
    args.push("--dev-esm");
  } else if (opts.devEsm === false) {
    args.push("--no-dev-esm");
  }
  if (opts.boundaryChecks === true) {
    args.push("--boundary-checks");
  } else if (opts.boundaryChecks === false) {
    args.push("--no-boundary-checks");
  }
  if (opts.useClient === "auto") {
    args.push("--use-client=auto");
  } else if (opts.useClient === true) {
    args.push("--use-client");
  } else if (opts.useClient === false) {
    args.push("--no-use-client");
  } else if (opts.useClientDefault === "auto") {
    args.push("--use-client-default=auto");
  } else if (opts.useClientDefault === true) {
    args.push("--use-client-default=always");
  } else if (opts.useClientDefault === false) {
    args.push("--use-client-default=off");
  }
  if (Array.isArray(opts.cfgs)) {
    for (const cfg of opts.cfgs) {
      args.push("--cfg", cfg);
    }
  }
  if (Array.isArray(opts.extraArgs) && opts.extraArgs.length > 0) {
    args.push(...opts.extraArgs);
  }
  return args;
}

function readDiskCacheEntry(cacheFile) {
  if (typeof cacheFile !== "string" || cacheFile.length === 0 || !isExistingFile(cacheFile)) {
    return null;
  }
  try {
    const diskEntry = JSON.parse(fs.readFileSync(cacheFile, "utf8"));
    return diskEntry && typeof diskEntry === "object" ? diskEntry : null;
  } catch {
    return null;
  }
}

function extractDepFilesFromCacheEntry(entry) {
  const deps = [];
  if (!entry || typeof entry !== "object") {
    return deps;
  }
  if (entry.report && Array.isArray(entry.report.dep_files)) {
    for (const dep of entry.report.dep_files) {
      if (typeof dep === "string" && dep.length > 0) {
        deps.push(dep);
      }
    }
  }
  if (Array.isArray(entry.lastDepFiles)) {
    for (const dep of entry.lastDepFiles) {
      if (typeof dep === "string" && dep.length > 0) {
        deps.push(dep);
      }
    }
  }
  return deps;
}

function readCachedDepFiles(configKey, cacheFile) {
  const seen = new Set();
  const out = [];
  const collect = (entry) => {
    if (!entry || entry.configKey !== configKey) {
      return;
    }
    for (const dep of extractDepFilesFromCacheEntry(entry)) {
      const resolved = path.resolve(dep);
      if (!seen.has(resolved)) {
        seen.add(resolved);
        out.push(resolved);
      }
    }
  };
  collect(inMemoryBuildCache.get(configKey));
  collect(readDiskCacheEntry(cacheFile));
  return out;
}

function isFreshCacheEntry(entry, configKey, chunkName) {
  if (
    !entry ||
    entry.configKey !== configKey ||
    entry.failed === true ||
    !entry.report ||
    typeof entry.report.program !== "string"
  ) {
    return false;
  }
  try {
    const { targetPath } = resolveTargetFromReport(entry.report, chunkName);
    if (!isExistingFile(targetPath)) {
      return false;
    }
  } catch {
    return false;
  }
  return !hasDepSnapshotChanged(entry.depSnapshot);
}

function tryLoadFreshCachedReport(configKey, cacheFile, chunkName) {
  const diskEntry = readDiskCacheEntry(cacheFile);
  if (diskEntry && diskEntry.configKey === configKey) {
    if (diskEntry.failed === true) {
      inMemoryBuildCache.set(configKey, diskEntry);
      return null;
    }
    if (isFreshCacheEntry(diskEntry, configKey, chunkName)) {
      inMemoryBuildCache.set(configKey, diskEntry);
      return diskEntry.report;
    }
    return null;
  }

  const memEntry = inMemoryBuildCache.get(configKey);
  if (isFreshCacheEntry(memEntry, configKey, chunkName)) {
    return memEntry.report;
  }
  return null;
}

function readPrevGoodReport(configKey, cacheFile) {
  const pick = (entry) => {
    if (!entry || entry.configKey !== configKey) {
      return null;
    }
    if (entry.report && typeof entry.report.program === "string") {
      return entry.report;
    }
    if (entry.lastGoodReport && typeof entry.lastGoodReport.program === "string") {
      return entry.lastGoodReport;
    }
    return null;
  };
  return pick(inMemoryBuildCache.get(configKey)) || pick(readDiskCacheEntry(cacheFile));
}

function writeCacheEntryToDisk(cacheFile, entry) {
  if (typeof cacheFile !== "string" || cacheFile.length === 0) {
    return;
  }
  const dir = path.dirname(cacheFile);
  const tmpFile = path.join(
    dir,
    `.${path.basename(cacheFile)}.${process.pid}.${Date.now()}.${Math.random().toString(16).slice(2, 8)}.tmp`
  );
  try {
    fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(tmpFile, JSON.stringify(entry), "utf8");
    fs.renameSync(tmpFile, cacheFile);
  } catch {
    try {
      fs.rmSync(tmpFile, { force: true });
    } catch {
      // non-fatal
    }
    if (entry.failed === true) {
      try {
        fs.rmSync(cacheFile, { force: true });
      } catch {
        // non-fatal
      }
    }
  }
}

function saveCachedReport(configKey, cacheFile, report) {
  const entry = {
    configKey,
    failed: false,
    report,
    depSnapshot: snapshotDepFiles(report.dep_files),
  };
  inMemoryBuildCache.set(configKey, entry);
  writeCacheEntryToDisk(cacheFile, entry);
}

function markCachedBuildFailed(configKey, cacheFile, lastDepFiles = [], lastGoodReport = null) {
  const entry = {
    configKey,
    failed: true,
    report: null,
    lastGoodReport: lastGoodReport && typeof lastGoodReport.program === "string" ? lastGoodReport : null,
    depSnapshot: null,
    lastDepFiles: Array.isArray(lastDepFiles) ? lastDepFiles : [],
  };
  inMemoryBuildCache.set(configKey, entry);
  writeCacheEntryToDisk(cacheFile, entry);
}

function registerDepPaths(loaderCtx, depPaths, opts = null, configKey = "") {
  if (!Array.isArray(depPaths)) {
    return;
  }
  const turbopackRoot =
    opts && typeof opts.turbopackRoot === "string" && opts.turbopackRoot.trim().length > 0
      ? path.resolve(opts.turbopackRoot.trim())
      : null;
  const realpathCache = turbopackRoot ? new Map() : null;
  const skippedOutsideRoot = [];
  const seenFiles = new Set();
  const seenDirs = new Set();

  for (const dep of depPaths) {
    if (typeof dep !== "string" || dep.length === 0) {
      continue;
    }
    const absDep = path.resolve(dep);
    if (turbopackRoot && !isPathInsideOrEqualDir(turbopackRoot, absDep, realpathCache)) {
      skippedOutsideRoot.push(absDep);
      continue;
    }
    let isDir = false;
    try {
      isDir = fs.statSync(absDep).isDirectory();
    } catch {
      // ignore missing dep in mocked setups
    }
    if (isDir && typeof loaderCtx.addContextDependency === "function") {
      if (!seenDirs.has(absDep)) {
        seenDirs.add(absDep);
        loaderCtx.addContextDependency(absDep);
      }
    } else if (typeof loaderCtx.addDependency === "function") {
      if (!seenFiles.has(absDep)) {
        seenFiles.add(absDep);
        loaderCtx.addDependency(absDep);
      }
    }
  }

  if (skippedOutsideRoot.length > 0 && turbopackRoot) {
    const resolutionAnchors = collectNextResolutionAnchors(turbopackRoot, realpathCache);
    const suggestedRoot = commonAncestorDir(
      [turbopackRoot, ...skippedOutsideRoot, ...resolutionAnchors],
      realpathCache
    );
    const safeSuggestedRoot =
      suggestedRoot && isSafeSuggestedTurbopackRoot(suggestedRoot, turbopackRoot, realpathCache)
        ? suggestedRoot
        : null;
    const warnKey = `${configKey}\0${canonicalPath(turbopackRoot, realpathCache)}\0${suggestedRoot ?? ""}`;
    if (!warnedOutOfRootDeps.has(warnKey)) {
      warnedOutOfRootDeps.add(warnKey);
      const sample = skippedOutsideRoot[0];
      const extra =
        skippedOutsideRoot.length > 1 ? ` (and ${skippedOutsideRoot.length - 1} more)` : "";
      const guidance = safeSuggestedRoot
        ? `Set \`turbopack: { root: ${JSON.stringify(safeSuggestedRoot)} }\` in your Next.js config`
        : "Set `turbopack.root` in your Next.js config to a common parent directory";
      console.warn(
        `[unplugin-mires] Skipping Turbopack dependency watch for "${sample}"${extra} because it lies outside \`turbopack.root\` ("${turbopackRoot}"). ` +
          `${guidance} to watch out-of-root Rust dependencies without restarting.`
      );
    }
  }
}

function collectFallbackDependencyPaths(opts, crateDir, cachedDepFiles = []) {
  const paths = [];
  if (Array.isArray(cachedDepFiles)) {
    paths.push(...cachedDepFiles);
  }

  const rootDirs = new Set([path.resolve(crateDir)]);
  if (typeof opts.manifestPath === "string" && opts.manifestPath.trim().length > 0) {
    const manifestAbs = resolveFrom(crateDir, opts.manifestPath.trim());
    if (isExistingFile(manifestAbs)) {
      paths.push(manifestAbs);
    }
    rootDirs.add(path.dirname(manifestAbs));
  }

  for (const rootDir of rootDirs) {
    for (const fileName of ["Cargo.toml", "Cargo.lock", "build.rs"]) {
      const candidate = path.join(rootDir, fileName);
      if (isExistingFile(candidate)) {
        paths.push(candidate);
      }
    }
    const srcDir = path.join(rootDir, "src");
    if (isExistingDirectory(srcDir)) {
      paths.push(srcDir);
      const tracked = [];
      collectDirTrackedFiles(srcDir, tracked);
      paths.push(...tracked);
    }
  }

  return paths;
}

function registerFallbackDependencies(
  loaderCtx,
  opts,
  crateDir,
  cachedDepFiles = [],
  configKey = ""
) {
  registerDepPaths(
    loaderCtx,
    collectFallbackDependencyPaths(opts, crateDir, cachedDepFiles),
    opts,
    configKey
  );
}

function isHostLinuxMusl() {
  if (process.platform !== "linux") {
    return false;
  }
  try {
    const report = process.report?.getReport?.();
    const glibc = report?.header?.glibcVersionRuntime;
    if (typeof glibc === "string" && glibc.trim().length > 0) {
      return false;
    }
    if (
      Array.isArray(report?.sharedObjects) &&
      report.sharedObjects.some(
        (entry) => typeof entry === "string" && /(?:^|\/)(?:ld-musl|libc\.musl)/i.test(entry)
      )
    ) {
      return true;
    }
  } catch {
    // ignore report probe failure
  }
  try {
    return fs.existsSync("/etc/alpine-release");
  } catch {
    return false;
  }
}

function isMiresCliShimBin(candidate) {
  try {
    const real = fs.realpathSync(candidate).replace(/\\/g, "/");
    if (MIRES_CLI_SHIM_PATH_RE.test(real)) {
      return true;
    }
  } catch {
    // ignore realpath failure
  }
  const lower = candidate.toLowerCase();
  if (lower.endsWith(".exe")) {
    return false;
  }
  try {
    const st = fs.statSync(candidate);
    if (!st.isFile() || st.size === 0 || st.size > 8192) {
      return false;
    }
    const buf = fs.readFileSync(candidate);
    if (buf.includes(0)) {
      return false;
    }
    const text = buf.toString("utf8");
    if (MIRES_CLI_SHIM_CONTENT_RE.test(text)) {
      return true;
    }
    if (
      text.includes("resolveBinaryPath") &&
      (text.includes("../index.mjs") || text.includes("../index.cjs"))
    ) {
      return true;
    }
  } catch {
    // ignore read failure
  }
  return false;
}

function resolveViaInstalledMiresCli(searchRoot, env, platform, arch) {
  let projectRequire;
  let cliPkgJsonPath;
  try {
    projectRequire = createRequire(path.join(searchRoot, "package.json"));
    cliPkgJsonPath = projectRequire.resolve("@mires/cli/package.json");
  } catch {
    return null;
  }

  const skipGlibc = platform === "linux" && process.platform === "linux" && isHostLinuxMusl();
  const target = MIRES_CLI_PLATFORM_PACKAGES.find(
    (entry) =>
      entry.platform === platform &&
      entry.arch === arch &&
      (!skipGlibc || entry.libc !== "glibc")
  );
  if (target) {
    try {
      const cliRequire = createRequire(cliPkgJsonPath);
      const nativeBin = cliRequire.resolve(`${target.pkg}/${target.binRelPath}`);
      if (typeof nativeBin === "string" && isExistingFile(nativeBin)) {
        return nativeBin;
      }
    } catch {
      // fall through to module helper or local .bin lookup
    }
  }

  try {
    const cliMod = projectRequire("@mires/cli");
    if (cliMod && typeof cliMod.resolveBinaryPath === "function") {
      const resolved = cliMod.resolveBinaryPath({ platform, arch, env });
      if (
        typeof resolved === "string" &&
        resolved.trim().length > 0 &&
        isExistingFile(resolved.trim())
      ) {
        return resolved.trim();
      }
    }
  } catch {
    // missing optional platform binary or ESM-only require: fall through cleanly
  }
  return null;
}

function findLocalNodeModulesBin(searchRoot, platform) {
  const binNames =
    platform === "win32" ? ["cargo-mires.exe", "cargo-mires.cmd"] : ["cargo-mires"];
  let cur = path.resolve(searchRoot);
  while (true) {
    const binDir = path.join(cur, "node_modules", ".bin");
    for (const name of binNames) {
      const candidate = path.join(binDir, name);
      if (isExistingFile(candidate)) {
        if (isMiresCliShimBin(candidate)) {
          continue;
        }
        return candidate;
      }
    }
    const parent = path.dirname(cur);
    if (parent === cur) {
      break;
    }
    cur = parent;
  }
  return null;
}

function resolveLoaderCargoMiresCommand(
  opts,
  crateDir,
  buildArgs,
  spawnEnv,
  platform = process.platform,
  arch = process.arch
) {
  const hasExplicitBin =
    (Array.isArray(opts.cargoMiresBin) && opts.cargoMiresBin.length > 0) ||
    (typeof opts.cargoMiresBin === "string" && opts.cargoMiresBin.trim().length > 0);
  const explicit = hasExplicitBin ? opts.cargoMiresBin : opts.cargoMires;

  if (Array.isArray(explicit) && explicit.length > 0) {
    return {
      command: explicit[0],
      invokedArgs: [...explicit.slice(1), ...buildArgs],
      allowCargoFallback: false,
    };
  }
  if (typeof explicit === "string" && explicit.trim().length > 0) {
    const command = explicit.trim();
    return {
      command,
      invokedArgs: buildArgs,
      allowCargoFallback: command === "cargo-mires",
    };
  }

  if (
    typeof spawnEnv?.MIRES_CLI_BINARY === "string" &&
    spawnEnv.MIRES_CLI_BINARY.trim().length > 0
  ) {
    return {
      command: spawnEnv.MIRES_CLI_BINARY.trim(),
      invokedArgs: buildArgs,
      allowCargoFallback: false,
    };
  }

  const roots = [];
  const seen = new Set();
  for (const dir of [opts.projectRoot, opts.turbopackRoot, crateDir]) {
    if (typeof dir === "string" && dir.trim().length > 0) {
      const resolved = path.resolve(dir.trim());
      if (!seen.has(resolved)) {
        seen.add(resolved);
        roots.push(resolved);
      }
    }
  }
  for (const root of roots) {
    const fromPkg = resolveViaInstalledMiresCli(root, spawnEnv, platform, arch);
    if (fromPkg) {
      return {
        command: fromPkg,
        invokedArgs: buildArgs,
        allowCargoFallback: false,
      };
    }
  }
  for (const root of roots) {
    const fromBin = findLocalNodeModulesBin(root, platform);
    if (fromBin) {
      return {
        command: fromBin,
        invokedArgs: buildArgs,
        allowCargoFallback: false,
      };
    }
  }

  return {
    command: "cargo-mires",
    invokedArgs: buildArgs,
    allowCargoFallback: true,
  };
}

/**
 * Webpack / Next.js Turbopack loader for `.mires-entry.mjs` sentinel files.
 *
 * Reuses fresh build cache output written by `getMiresTurbopackConfig` (avoiding startup
 * double-builds and duplicate multi-chunk rebuilds), recompiles via `cargo-mires build
 * --message-format=json` whenever tracked Rust inputs change, registers every Rust source &
 * manifest dependency via `this.addDependency(...)` / `this.addContextDependency(...)`, applies
 * per-chunk `"use client"` tagging, and preserves Rust source maps via `this.callback(...)`.
 */
const BUILD_WARNING_ANSI_RE = /\x1b\[[0-9;]*[A-Za-z]/g;

function extractBuildWarnings(stderr) {
  if (typeof stderr !== "string" || stderr.trim().length === 0) {
    return [];
  }
  const lines = stderr.split(/\r?\n/);
  const blocks = [];
  let current = null;
  for (const rawLine of lines) {
    const clean = rawLine.replace(BUILD_WARNING_ANSI_RE, "");
    const trimmed = clean.trimStart();
    if (/^warning(?:\[[^\]]+\])?:/i.test(trimmed)) {
      if (current) {
        blocks.push(current.join("\n"));
      }
      current = [clean.trimEnd()];
    } else if (current) {
      if (
        trimmed.length > 0 &&
        /^\s+(?:-->|=\s*(?:note|help):|\d*\s*\|)/.test(clean)
      ) {
        current.push(clean.trimEnd());
      } else {
        blocks.push(current.join("\n"));
        current = null;
      }
    }
  }
  if (current) {
    blocks.push(current.join("\n"));
  }
  return blocks;
}

function forwardBuildWarnings(stderr) {
  for (const warning of extractBuildWarnings(stderr)) {
    console.warn(warning);
  }
}

module.exports = function miresTurbopackLoader(source) {
  const opts = typeof this.getOptions === "function" ? this.getOptions() : {};
  const crateDir = opts.crateDir ? path.resolve(opts.crateDir) : process.cwd();
  const profile =
    opts.profile ?? (process.env.NODE_ENV === "production" ? "release-speed" : "dev");
  const chunkName =
    (typeof opts.chunk === "string" && opts.chunk.length > 0 ? opts.chunk : null) ??
    parseSentinelChunk(source);
  const resolveEffectiveUseClient = (report) => {
    if (opts.useClient !== undefined) {
      return opts.useClient;
    }
    if (report && typeof report.use_client === "string") {
      if (report.use_client === "off") return false;
      if (report.use_client === "always") return true;
      if (report.use_client === "auto") return "auto";
    }
    return opts.useClientDefault ?? "auto";
  };
  const resolveTargetUseClient = (report, targetPath) => {
    const resolved = resolveEffectiveUseClient(report);
    if (resolved === false) {
      return false;
    }
    const resolvedTarget = targetPath ? path.resolve(targetPath) : null;
    const matchedChunk =
      report && Array.isArray(report.chunks) && resolvedTarget
        ? report.chunks.find(
            (c) =>
              c && typeof c.path === "string" && path.resolve(c.path) === resolvedTarget
          ) ?? null
        : null;
    const effectiveChunkName =
      chunkName ??
      (matchedChunk && typeof matchedChunk.name === "string" ? matchedChunk.name : null);
    if (
      typeof effectiveChunkName === "string" &&
      effectiveChunkName.toLowerCase() === "ssr"
    ) {
      return false;
    }
    if (
      matchedChunk &&
      matchedChunk.kind === "shared" &&
      !(typeof matchedChunk.name === "string" && matchedChunk.name.endsWith(".client"))
    ) {
      return false;
    }
    const isPrimaryTarget =
      !chunkName &&
      report &&
      typeof report.program === "string" &&
      resolvedTarget !== null &&
      path.resolve(report.program) === resolvedTarget;
    if (resolved === true) {
      if (!isPrimaryTarget) {
        return "auto";
      }
      if (reportHasSeparateClientChunk(report, targetPath)) {
        return "auto";
      }
    }
    return resolved;
  };
  const args = buildLoaderCargoArgs(opts, crateDir, profile);
  const configKey =
    typeof opts.configKey === "string" && opts.configKey.length > 0
      ? opts.configKey
      : JSON.stringify({ crateDir, profile, args });
  const isProduction = process.env.NODE_ENV === "production" || this.mode === "production";
  const canEmitDevErrorFallback = !isProduction && typeof this.emitError === "function";

  const outcome = withBuildLock(opts.cacheFile, () => {
    const recordFailure = (errorMessage) => {
      const prevDepFiles = readCachedDepFiles(configKey, opts.cacheFile);
      const prevGoodReport = readPrevGoodReport(configKey, opts.cacheFile);
      // Invalidate freshness while retaining tracked dep_files and lastGoodReport so reverting to
      // the pre-error source still rebuilds cleanly and Turbopack keeps watching Rust inputs.
      markCachedBuildFailed(configKey, opts.cacheFile, prevDepFiles, prevGoodReport);

      let fallbackTargetPath = null;
      let fallbackRawCode = null;
      // In Next 15/16 Turbopack dev mode, throwing from a loader replaces the module with an
      // importless `MODULE_UNPARSABLE` stub, causing Turbopack to re-split chunks on error and
      // split them back on repair. Turbopack's client HMR `mergeEcmascriptChunksUpdates` re-adds
      // cancelled chunks via `chunks[k] == null` instead of `chunksA[k] == null`, leaving
      // `modified` empty and the open browser tab stale until the next edit. Reporting the error
      // via `this.emitError` while returning the previous emitted module preserves the chunk graph,
      // still triggers the dev overlay and HTTP 500 response, and recovers live on repair.
      if (canEmitDevErrorFallback && prevGoodReport) {
        try {
          const { targetPath } = resolveTargetFromReport(prevGoodReport, chunkName);
          if (isExistingFile(targetPath)) {
            fallbackTargetPath = targetPath;
            fallbackRawCode = fs.readFileSync(targetPath, "utf8");
          }
        } catch {
          // fall through to throwing the error
        }
      }

      return {
        ok: false,
        errorMessage,
        prevDepFiles,
        prevGoodReport,
        fallbackTargetPath,
        fallbackRawCode,
      };
    };

    let report = tryLoadFreshCachedReport(configKey, opts.cacheFile, chunkName);

    if (!report) {
      if (!isExistingDirectory(crateDir)) {
        return recordFailure(
          `mires-turbopack-loader: Mires crate directory does not exist: "${crateDir}". ` +
            "Check `crateDir` in your Mires Next.js config."
        );
      }

      const spawnEnv =
        opts.env && typeof opts.env === "object" ? { ...process.env, ...opts.env } : process.env;

      let { command, invokedArgs, allowCargoFallback } = resolveLoaderCargoMiresCommand(
        opts,
        crateDir,
        args,
        spawnEnv
      );

      let res = spawnSync(command, invokedArgs, {
        cwd: crateDir,
        env: spawnEnv,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
        windowsHide: true,
      });
      if (res.error && res.error.code === "ENOENT" && allowCargoFallback) {
        command = "cargo";
        invokedArgs = ["mires", ...args];
        res = spawnSync(command, invokedArgs, {
          cwd: crateDir,
          env: spawnEnv,
          encoding: "utf8",
          stdio: ["ignore", "pipe", "pipe"],
          windowsHide: true,
        });
      }
      if (res.error) {
        return recordFailure(
          `mires-turbopack-loader: Mires toolchain (\`${allowCargoFallback ? "cargo-mires" : command}\`) not found (${res.error.message}). ` +
            "Install with `cargo binstall cargo-mires && cargo mires setup`."
        );
      }
      if (res.status !== 0) {
        const detail = (res.stderr || res.stdout || "").trim();
        const exitDesc = res.signal ? `signal ${res.signal}` : `exit ${res.status}`;
        return recordFailure(formatTurbopackBuildError(exitDesc, detail));
      }

      forwardBuildWarnings(res.stderr ?? "");

      const trimmed = (res.stdout || "").trim();
      try {
        report = JSON.parse(trimmed);
      } catch {
        for (const line of trimmed.split(/\r?\n/).reverse()) {
          if (line.trim().startsWith("{")) {
            try {
              report = JSON.parse(line.trim());
              break;
            } catch {
              // keep scanning
            }
          }
        }
      }
      if (!report || typeof report.program !== "string") {
        return recordFailure(
          "mires-turbopack-loader: cargo-mires returned malformed JSON build report"
        );
      }

      saveCachedReport(configKey, opts.cacheFile, report);
    }

    const { targetPath, sourceMapPath } = resolveTargetFromReport(report, chunkName);
    const rawCode = fs.readFileSync(targetPath, "utf8");
    const rawMap =
      opts.sourceMap !== false && sourceMapPath && isExistingFile(sourceMapPath)
        ? fs.readFileSync(sourceMapPath, "utf8")
        : null;

    return {
      ok: true,
      report,
      targetPath,
      sourceMapPath,
      rawCode,
      rawMap,
    };
  });

  if (!outcome.ok) {
    registerFallbackDependencies(this, opts, crateDir, outcome.prevDepFiles, configKey);
    const err = new Error(outcome.errorMessage);
    if (outcome.fallbackRawCode !== null && canEmitDevErrorFallback) {
      let fallbackCode =
        typeof this.resourcePath === "string" && this.resourcePath.length > 0
          ? rewriteRelativeModuleSpecifiers(
              outcome.fallbackRawCode,
              path.dirname(this.resourcePath),
              path.dirname(outcome.fallbackTargetPath)
            )
          : outcome.fallbackRawCode;
      fallbackCode = stripSourceMappingUrl(fallbackCode);
      if (
        shouldPrependUseClient(
          outcome.fallbackRawCode,
          resolveTargetUseClient(outcome.prevGoodReport, outcome.fallbackTargetPath),
          outcome.fallbackTargetPath
        )
      ) {
        fallbackCode = `"use client";\n${fallbackCode}`;
      }
      this.emitError(err);
      if (typeof this.callback === "function") {
        this.callback(null, fallbackCode);
        return undefined;
      }
      return fallbackCode;
    }
    throw err;
  }

  registerDepPaths(this, outcome.report.dep_files, opts, configKey);

  let code =
    typeof this.resourcePath === "string" && this.resourcePath.length > 0
      ? rewriteRelativeModuleSpecifiers(
          outcome.rawCode,
          path.dirname(this.resourcePath),
          path.dirname(outcome.targetPath)
        )
      : outcome.rawCode;
  let map = null;

  if (opts.sourceMap === false) {
    code = stripSourceMappingUrl(code);
  } else if (outcome.rawMap !== null) {
    try {
      map = JSON.parse(outcome.rawMap);
    } catch (err) {
      throw new Error(
        `mires-turbopack-loader: failed to parse source map "${outcome.sourceMapPath}": ${
          err instanceof Error ? err.message : String(err)
        }`
      );
    }
    code = stripSourceMappingUrl(code);
  }

  const effectiveUseClient = resolveTargetUseClient(outcome.report, outcome.targetPath);

  if (shouldPrependUseClient(outcome.rawCode, effectiveUseClient, outcome.targetPath)) {
    code = `"use client";\n${code}`;
    if (map && typeof map.mappings === "string") {
      map = { ...map, mappings: `;${map.mappings}` };
    }
  }

  if (typeof this.callback === "function") {
    this.callback(null, code, map ?? undefined);
    return undefined;
  }
  return code;
};
