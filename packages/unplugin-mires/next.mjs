import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  buildCargoMiresArgs,
  createMiresBuildSession,
  DEFAULT_VIRTUAL_ID,
  normalizeVirtualId,
  resolveCargoMiresCommand,
  resolveFrom,
  toPosixRelativeImport,
} from "./core.mjs";
import { isNextDevFallbackWebpackConfig, MiresWebpackPlugin } from "./webpack.mjs";

const TURBOPACK_LOADER_PATH = path.join(
  path.dirname(fileURLToPath(import.meta.url)),
  "turbopack-loader.cjs"
);
const TURBOPACK_ENTRY_SUFFIX = ".mires-entry.mjs";
const IGNORED_SCAN_DIRS = new Set(["target", "node_modules", ".git", ".next"]);
const VALID_CHUNK_NAME_RE = /^[A-Za-z0-9_$-]+$/;
const warnedOutOfRootConfigs = new Set();

function normalizeNextMiresOptions(miresOptions = {}) {
  const normalized = { ...miresOptions };
  if (normalized.package === undefined && typeof normalized.packageName === "string") {
    normalized.package = normalized.packageName;
  }
  if (normalized.emitDts === undefined && normalized.dts !== undefined) {
    normalized.emitDts = normalized.dts;
  }
  return normalized;
}

function sanitizeSentinelSegment(raw) {
  return String(raw)
    .replace(/^virtual:/, "")
    .replace(/[^A-Za-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function buildSafeTurbopackCrateKey(resolvedCrateDir, pkgName, virtualId) {
  const baseRaw =
    typeof pkgName === "string" && pkgName.trim().length > 0
      ? pkgName.trim()
      : path.basename(resolvedCrateDir);
  const safeBase = sanitizeSentinelSegment(baseRaw) || "crate";
  const digest = crypto
    .createHash("sha256")
    .update(`${canonicalPath(resolvedCrateDir)}\0${pkgName ?? ""}\0${virtualId}`)
    .digest("hex")
    .slice(0, 8);
  return `${safeBase}-${digest}`;
}

function resolveTurbopackOutDir(projectRoot, resolvedCrateDir, normalized, virtualId) {
  if (typeof normalized.outDir === "string" && normalized.outDir.trim().length > 0) {
    return normalized.outDir;
  }
  const envTargetDir =
    normalized.env &&
    typeof normalized.env === "object" &&
    typeof normalized.env.CARGO_TARGET_DIR === "string"
      ? normalized.env.CARGO_TARGET_DIR
      : process.env.CARGO_TARGET_DIR;
  const configuredTargetDir =
    typeof normalized.targetDir === "string" && normalized.targetDir.trim().length > 0
      ? resolveFrom(resolvedCrateDir, normalized.targetDir.trim())
      : typeof envTargetDir === "string" && envTargetDir.trim().length > 0
        ? resolveFrom(resolvedCrateDir, envTargetDir.trim())
        : null;
  const targetDirOutsideRoot =
    configuredTargetDir !== null && !isPathInsideOrEqualDir(projectRoot, configuredTargetDir);
  if (!isPathInsideOrEqualDir(projectRoot, resolvedCrateDir) || targetDirOutsideRoot) {
    const safeCrateKey = buildSafeTurbopackCrateKey(
      resolvedCrateDir,
      normalized.package,
      virtualId
    );
    return path.join(projectRoot, "target", "mires-turbopack", "out", safeCrateKey);
  }
  return undefined;
}

function canonicalPath(targetPath) {
  const abs = path.resolve(targetPath);
  try {
    return fs.realpathSync(abs);
  } catch {
    // Walk up to the deepest existing ancestor so symlinks like /var -> /private/var
    // resolve consistently even for not-yet-created paths.
    const tail = [];
    let cur = abs;
    while (true) {
      const parent = path.dirname(cur);
      if (parent === cur) {
        return abs;
      }
      tail.push(path.basename(cur));
      cur = parent;
      try {
        const realAncestor = fs.realpathSync(cur);
        return path.join(realAncestor, ...tail.reverse());
      } catch {
        // continue walking up
      }
    }
  }
}

function isPathInsideDir(parentDir, targetPath) {
  const resolvedParent = canonicalPath(parentDir);
  const resolvedTarget = canonicalPath(targetPath);
  const rel = path.relative(resolvedParent, resolvedTarget);
  return rel !== "" && rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel);
}

function isPathInsideOrEqualDir(parentDir, targetPath) {
  const resolvedParent = canonicalPath(parentDir);
  const resolvedTarget = canonicalPath(targetPath);
  const rel = path.relative(resolvedParent, resolvedTarget);
  return rel === "" || (rel !== ".." && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel));
}

function commonAncestorDir(paths) {
  if (!Array.isArray(paths) || paths.length === 0) {
    return null;
  }
  const canonicals = paths.map((p) => canonicalPath(p));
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

function toCanonicalPosixRelativeImport(fromDir, targetPath) {
  return toPosixRelativeImport(canonicalPath(fromDir), canonicalPath(targetPath));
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

function findNearestNextHostDir(startDir) {
  let cur = canonicalPath(startDir);
  while (true) {
    // Check logical ancestor existence without calling realpath on `node_modules/next`,
    // so symlinks into a global pnpm store never pull `turbopack.root` outside the repo.
    if (isExistingDirectory(path.join(cur, "node_modules", "next"))) {
      return cur;
    }
    const parent = path.dirname(cur);
    if (parent === cur) {
      return null;
    }
    cur = parent;
  }
}

function findNearestWorkspaceRoot(startDir) {
  let cur = canonicalPath(startDir);
  while (true) {
    if (isJsWorkspaceRootWithDeps(cur)) {
      return cur;
    }
    const parent = path.dirname(cur);
    if (parent === cur) {
      return null;
    }
    cur = parent;
  }
}

function collectNextResolutionAnchors(projectRoot) {
  const anchors = [];
  const nextHostDir = findNearestNextHostDir(projectRoot);
  if (nextHostDir) {
    anchors.push(nextHostDir);
  }
  const workspaceRoot = findNearestWorkspaceRoot(projectRoot);
  if (workspaceRoot && !anchors.includes(workspaceRoot)) {
    anchors.push(workspaceRoot);
  }
  return anchors;
}

function isSafeAutoTurbopackRoot(candidateDir, projectRoot) {
  const candidate = canonicalPath(candidateDir);
  const project = canonicalPath(projectRoot);
  if (candidate === project || !isPathInsideOrEqualDir(candidate, project)) {
    return false;
  }
  if (path.dirname(candidate) === candidate) {
    return false;
  }
  try {
    const rawHome = os.homedir();
    if (rawHome && isPathInsideOrEqualDir(candidate, canonicalPath(rawHome))) {
      return false;
    }
  } catch {
    // ignore unavailable homedir
  }
  try {
    const rawTmp = os.tmpdir();
    if (rawTmp && isPathInsideOrEqualDir(candidate, canonicalPath(rawTmp))) {
      return false;
    }
  } catch {
    // ignore unavailable tmpdir
  }
  if (process.platform !== "win32") {
    const posixTmp = canonicalPath("/tmp");
    if (isPathInsideOrEqualDir(candidate, posixTmp)) {
      return false;
    }
  }
  return true;
}

function formatOutOfRootWarning(currentRoot, outsidePaths, suggestedRoot, hasOutputFileTracingRoot) {
  const sample = outsidePaths[0];
  const extra = outsidePaths.length > 1 ? ` (and ${outsidePaths.length - 1} more)` : "";
  const rootField = hasOutputFileTracingRoot ? "outputFileTracingRoot / turbopack.root" : "turbopack.root";
  const snippet = suggestedRoot
    ? `Set \`turbopack: { root: ${JSON.stringify(suggestedRoot)} }\` in your Next.js config` +
      (hasOutputFileTracingRoot
        ? ` (and align \`outputFileTracingRoot\` to ${JSON.stringify(suggestedRoot)})`
        : "")
    : "Set `turbopack.root` in your Next.js config to a common parent directory enclosing both your Next.js app and Rust crate dependencies";
  return (
    `[unplugin-mires] Rust crate dependency "${sample}"${extra} lies outside ${rootField} ("${currentRoot}"). ` +
    `Skipping Turbopack file watching for out-of-root Rust dependencies to avoid a Turbopack root error. ` +
    `${snippet} to enable live Rust rebuilds across those paths.`
  );
}

function isRustIdentStart(ch) {
  const c = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95;
}

function isRustIdentPart(ch) {
  const c = ch.charCodeAt(0);
  return (
    (c >= 65 && c <= 90) ||
    (c >= 97 && c <= 122) ||
    (c >= 48 && c <= 57) ||
    c === 95
  );
}

function skipRustTrivia(src, pos) {
  const len = src.length;
  let i = pos;
  while (i < len) {
    const ch = src[i];
    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n" || ch === "\uFEFF") {
      i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && src[i + 1] === "/") {
      i += 2;
      while (i < len && src[i] !== "\n" && src[i] !== "\r") {
        i += 1;
      }
      continue;
    }
    if (ch === "/" && i + 1 < len && src[i + 1] === "*") {
      i += 2;
      let depth = 1;
      while (i < len && depth > 0) {
        if (src[i] === "/" && i + 1 < len && src[i + 1] === "*") {
          depth += 1;
          i += 2;
        } else if (src[i] === "*" && i + 1 < len && src[i + 1] === "/") {
          depth -= 1;
          i += 2;
        } else {
          i += 1;
        }
      }
      continue;
    }
    break;
  }
  return i;
}

function readRustRawString(src, pos) {
  const len = src.length;
  let i = pos;
  if ((src[i] === "b" || src[i] === "c") && i + 1 < len && src[i + 1] === "r") {
    i += 2;
  } else if (src[i] === "r") {
    i += 1;
  } else {
    return null;
  }
  let hashes = 0;
  while (i < len && src[i] === "#") {
    hashes += 1;
    i += 1;
  }
  if (i >= len || src[i] !== '"') {
    return null;
  }
  i += 1;
  const contentStart = i;
  while (i < len) {
    if (src[i] === '"') {
      let matched = 0;
      while (matched < hashes && i + 1 + matched < len && src[i + 1 + matched] === "#") {
        matched += 1;
      }
      if (matched === hashes) {
        return { value: src.slice(contentStart, i), next: i + 1 + hashes };
      }
    }
    i += 1;
  }
  return { value: null, next: len };
}

function readRustQuotedString(src, pos) {
  const len = src.length;
  let i = pos;
  if ((src[i] === "b" || src[i] === "c") && i + 1 < len && src[i + 1] === '"') {
    i += 1;
  }
  if (i >= len || src[i] !== '"') {
    return null;
  }
  i += 1;
  let out = "";
  while (i < len) {
    const ch = src[i];
    if (ch === "\\") {
      if (i + 1 < len) {
        out += src[i + 1];
        i += 2;
        continue;
      }
      return { value: null, next: len };
    }
    if (ch === '"') {
      return { value: out, next: i + 1 };
    }
    out += ch;
    i += 1;
  }
  return { value: null, next: len };
}

function skipRustCharLiteral(src, pos) {
  const len = src.length;
  let i = pos;
  if (src[i] === "b" && i + 1 < len && src[i + 1] === "'") {
    i += 1;
  }
  if (i >= len || src[i] !== "'") {
    return null;
  }
  if (i + 1 < len && src[i + 1] === "\\") {
    i += 2;
    while (i < len && src[i] !== "'" && src[i] !== "\n" && src[i] !== "\r") {
      if (src[i] === "\\" && i + 1 < len) {
        i += 2;
      } else {
        i += 1;
      }
    }
    return i < len && src[i] === "'" ? i + 1 : i;
  }
  if (i + 2 < len && src[i + 1] !== "'" && src[i + 1] !== "\n" && src[i + 1] !== "\r" && src[i + 2] === "'") {
    return i + 3;
  }
  return null;
}

function skipRustStringOrChar(src, pos) {
  const raw = readRustRawString(src, pos);
  if (raw) {
    return raw.next;
  }
  const quoted = readRustQuotedString(src, pos);
  if (quoted) {
    return quoted.next;
  }
  const chEnd = skipRustCharLiteral(src, pos);
  if (chEnd !== null) {
    return chEnd;
  }
  return null;
}

function readBalancedGroup(src, openPos, openChar, closeChar) {
  const len = src.length;
  if (openPos >= len || src[openPos] !== openChar) {
    return null;
  }
  let i = openPos + 1;
  let depth = 1;
  while (i < len && depth > 0) {
    const nextTrivia = skipRustTrivia(src, i);
    if (nextTrivia !== i) {
      i = nextTrivia;
      continue;
    }
    const afterLit = skipRustStringOrChar(src, i);
    if (afterLit !== null) {
      i = afterLit;
      continue;
    }
    const ch = src[i];
    if (ch === openChar) {
      depth += 1;
    } else if (ch === closeChar) {
      depth -= 1;
      if (depth === 0) {
        return { body: src.slice(openPos + 1, i), next: i + 1 };
      }
    }
    i += 1;
  }
  return null;
}

function splitTopLevelMetaItems(body) {
  const items = [];
  const len = body.length;
  let i = 0;
  let start = 0;
  let parenDepth = 0;
  let bracketDepth = 0;
  let braceDepth = 0;

  while (i < len) {
    const nextTrivia = skipRustTrivia(body, i);
    if (nextTrivia !== i) {
      i = nextTrivia;
      continue;
    }
    const afterLit = skipRustStringOrChar(body, i);
    if (afterLit !== null) {
      i = afterLit;
      continue;
    }
    const ch = body[i];
    if (ch === "(") parenDepth += 1;
    else if (ch === ")") parenDepth = Math.max(0, parenDepth - 1);
    else if (ch === "[") bracketDepth += 1;
    else if (ch === "]") bracketDepth = Math.max(0, bracketDepth - 1);
    else if (ch === "{") braceDepth += 1;
    else if (ch === "}") braceDepth = Math.max(0, braceDepth - 1);
    else if (ch === "," && parenDepth === 0 && bracketDepth === 0 && braceDepth === 0) {
      items.push(body.slice(start, i));
      start = i + 1;
    }
    i += 1;
  }
  if (start < len) {
    items.push(body.slice(start));
  }
  return items;
}

function extractChunkNamesFromAttributeBody(attrBody, outSet) {
  let i = skipRustTrivia(attrBody, 0);
  const len = attrBody.length;
  if (i >= len) {
    return;
  }

  // Parse attribute path: optional leading `::`, then `seg (:: seg)*`.
  let lastSeg = "";
  if (attrBody[i] === ":" && i + 1 < len && attrBody[i + 1] === ":") {
    i = skipRustTrivia(attrBody, i + 2);
  }
  while (i < len && isRustIdentStart(attrBody[i])) {
    const segStart = i;
    i += 1;
    while (i < len && isRustIdentPart(attrBody[i])) {
      i += 1;
    }
    lastSeg = attrBody.slice(segStart, i);
    const afterSeg = skipRustTrivia(attrBody, i);
    if (afterSeg + 1 < len && attrBody[afterSeg] === ":" && attrBody[afterSeg + 1] === ":") {
      i = skipRustTrivia(attrBody, afterSeg + 2);
      continue;
    }
    i = afterSeg;
    break;
  }

  if (i >= len || attrBody[i] !== "(") {
    return;
  }
  const group = readBalancedGroup(attrBody, i, "(", ")");
  if (!group) {
    return;
  }

  if (lastSeg === "cfg_attr") {
    const items = splitTopLevelMetaItems(group.body);
    for (let idx = 1; idx < items.length; idx += 1) {
      extractChunkNamesFromAttributeBody(items[idx], outSet);
    }
    return;
  }

  if (lastSeg !== "js_export" && lastSeg !== "component") {
    return;
  }

  for (const item of splitTopLevelMetaItems(group.body)) {
    let pos = skipRustTrivia(item, 0);
    if (pos >= item.length || !isRustIdentStart(item[pos])) {
      continue;
    }
    const keyStart = pos;
    pos += 1;
    while (pos < item.length && isRustIdentPart(item[pos])) {
      pos += 1;
    }
    if (item.slice(keyStart, pos) !== "chunk") {
      continue;
    }
    pos = skipRustTrivia(item, pos);
    if (pos >= item.length || item[pos] !== "=" || item[pos + 1] === "=") {
      continue;
    }
    pos = skipRustTrivia(item, pos + 1);
    const str = readRustRawString(item, pos) ?? readRustQuotedString(item, pos);
    if (str && typeof str.value === "string") {
      const candidate = str.value.trim();
      if (candidate.length > 0 && VALID_CHUNK_NAME_RE.test(candidate)) {
        outSet.add(candidate);
      }
    }
  }
}

export function extractChunkNamesFromRustSource(source) {
  const names = new Set();
  if (typeof source !== "string" || source.length === 0) {
    return [];
  }
  const len = source.length;
  let i = 0;

  while (i < len) {
    const nextTrivia = skipRustTrivia(source, i);
    if (nextTrivia !== i) {
      i = nextTrivia;
      continue;
    }
    const afterLit = skipRustStringOrChar(source, i);
    if (afterLit !== null) {
      i = afterLit;
      continue;
    }
    if (source[i] === "#") {
      const afterHash = skipRustTrivia(source, i + 1);
      if (afterHash < len && source[afterHash] === "[") {
        const attrGroup = readBalancedGroup(source, afterHash, "[", "]");
        if (attrGroup) {
          extractChunkNamesFromAttributeBody(attrGroup.body, names);
          i = attrGroup.next;
          continue;
        }
      }
    }
    i += 1;
  }

  return Array.from(names).sort((a, b) => a.localeCompare(b));
}

function collectRustSourceFiles(dirPath, outFiles, depth = 0) {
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
    if (entry.name.startsWith(".")) {
      continue;
    }
    const full = path.join(dirPath, entry.name);
    if (entry.isDirectory()) {
      if (!IGNORED_SCAN_DIRS.has(entry.name)) {
        collectRustSourceFiles(full, outFiles, depth + 1);
      }
    } else if (entry.isFile() && entry.name.endsWith(".rs")) {
      outFiles.push(full);
    }
  }
}

function discoverChunkNamesFromCrate(crateDir, manifestPath) {
  const srcDirs = new Set([path.join(crateDir, "src")]);
  if (typeof manifestPath === "string" && manifestPath.trim().length > 0) {
    const manifestAbs = resolveFrom(crateDir, manifestPath.trim());
    srcDirs.add(path.join(path.dirname(manifestAbs), "src"));
  }

  const rsFiles = [];
  for (const srcDir of srcDirs) {
    collectRustSourceFiles(srcDir, rsFiles);
  }
  rsFiles.sort((a, b) => a.localeCompare(b));

  const discovered = new Set();
  for (const rsFile of rsFiles) {
    try {
      const source = fs.readFileSync(rsFile, "utf8");
      for (const name of extractChunkNamesFromRustSource(source)) {
        discovered.add(name);
      }
    } catch {
      // ignore unreadable source file
    }
  }
  return Array.from(discovered).sort((a, b) => a.localeCompare(b));
}

function writeSentinelIfChanged(filePath, content) {
  try {
    if (fs.existsSync(filePath) && fs.readFileSync(filePath, "utf8") === content) {
      return;
    }
  } catch {
    // rewrite below
  }
  fs.writeFileSync(filePath, content, "utf8");
}

function compactDefined(obj) {
  const out = {};
  for (const [key, value] of Object.entries(obj)) {
    if (value !== undefined) {
      out[key] = value;
    }
  }
  return out;
}

function collectDeclaredChunkNames(chunksOption) {
  const names = [];
  if (Array.isArray(chunksOption)) {
    for (const raw of chunksOption) {
      if (typeof raw === "string") {
        const idx = raw.indexOf(":");
        const name = idx > 0 ? raw.slice(0, idx).trim() : "";
        if (name) {
          names.push(name);
        }
      }
    }
  } else if (chunksOption && typeof chunksOption === "object") {
    for (const name of Object.keys(chunksOption)) {
      if (name.trim().length > 0) {
        names.push(name.trim());
      }
    }
  }
  return names;
}

function buildMiresTurbopackConfig(miresOptions = {}, rootContext = {}) {
  const normalized = normalizeNextMiresOptions(miresOptions);
  const projectRoot = path.resolve(normalized.projectRoot ?? process.cwd());
  const virtualId = normalizeVirtualId(normalized.virtualId, "next-plugin-mires");
  const resolvedProfile =
    normalized.profile ?? (process.env.NODE_ENV === "production" ? "release-speed" : "dev");
  const resolvedCrateDir = normalized.crateDir
    ? path.resolve(projectRoot, normalized.crateDir)
    : projectRoot;
  const effectiveOutDir = resolveTurbopackOutDir(
    projectRoot,
    resolvedCrateDir,
    normalized,
    virtualId
  );

  const sessionOptions = {
    ...normalized,
    ...(normalized.useClient === undefined
      ? { useClientDefault: normalized.useClientDefault ?? "auto" }
      : {}),
    crateDir: resolvedCrateDir,
    projectRoot,
    profile: resolvedProfile,
    ...(effectiveOutDir !== undefined ? { outDir: effectiveOutDir } : {}),
  };

  const session = createMiresBuildSession(sessionOptions, {
    label: "next-plugin-mires",
    defaultProfile: resolvedProfile,
    dtsHeader: "// Auto-generated by unplugin-mires. Do not edit manually.",
  });

  // Next owns .next and can clear it or exclude it from module resolution. Keep loader
  // entries beside the emitted modules so imports of sibling chunks and the shim still work.
  const cacheDir = path.join(projectRoot, "target", "mires-turbopack");
  fs.mkdirSync(cacheDir, { recursive: true });
  const customSegment =
    virtualId === DEFAULT_VIRTUAL_ID ? "" : sanitizeSentinelSegment(virtualId);
  const prefix = customSegment ? `${customSegment}-` : "";
  const entrySuffix = customSegment
    ? `.mires-entry-${customSegment}.mjs`
    : TURBOPACK_ENTRY_SUFFIX;
  const buildArgs = buildCargoMiresArgs(sessionOptions, resolvedProfile);
  const configKey = JSON.stringify({
    crateDir: resolvedCrateDir,
    profile: resolvedProfile,
    args: buildArgs,
  });
  const cacheFile = path.join(cacheDir, `${prefix}build-cache.json`);

  let report = null;
  try {
    ({ report } = session.buildSync());
  } catch (err) {
    if (process.env.NODE_ENV !== "development") {
      throw err;
    }
  }

  let prevCachedEntry = null;
  if (!report && fs.existsSync(cacheFile)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(cacheFile, "utf8"));
      if (parsed && typeof parsed === "object" && parsed.configKey === configKey) {
        prevCachedEntry = parsed;
      }
    } catch {
      // ignore unreadable previous cache
    }
  }

  const sentinelDir =
    report && isPathInsideDir(projectRoot, report.program)
      ? path.dirname(report.program)
      : cacheDir;

  // React Server Components re-import the transformed client entry by filename.
  // Turbopack's `as` option gives it a synthetic suffix that cannot be resolved on disk.
  const entrySentinel = path.join(sentinelDir, `${prefix}entry${entrySuffix}`);
  writeSentinelIfChanged(
    entrySentinel,
    `// mires-turbopack-sentinel:${JSON.stringify({ chunk: null })}\n`
  );

  const aliases = {};
  aliases[virtualId] = toCanonicalPosixRelativeImport(projectRoot, entrySentinel);

  const chunkNames = new Set();
  if (report) {
    for (const [name, chunk] of session.getChunksByName().entries()) {
      if (chunk.kind !== "shared") {
        chunkNames.add(name);
      }
    }
  } else {
    if (Array.isArray(prevCachedEntry?.report?.chunks)) {
      for (const chunk of prevCachedEntry.report.chunks) {
        if (
          chunk &&
          typeof chunk === "object" &&
          chunk.kind !== "shared" &&
          typeof chunk.name === "string" &&
          chunk.name.trim().length > 0
        ) {
          chunkNames.add(chunk.name.trim());
        }
      }
    }
    if (normalized.discoverChunks !== "off") {
      for (const discovered of discoverChunkNamesFromCrate(
        resolvedCrateDir,
        normalized.manifestPath
      )) {
        chunkNames.add(discovered);
      }
    }
  }
  for (const declared of collectDeclaredChunkNames(normalized.chunks)) {
    chunkNames.add(declared);
  }

  for (const chunkName of chunkNames) {
    const safeChunk = sanitizeSentinelSegment(chunkName) || "chunk";
    const chunkSentinel = path.join(sentinelDir, `${prefix}chunk-${safeChunk}${entrySuffix}`);
    writeSentinelIfChanged(
      chunkSentinel,
      `// mires-turbopack-sentinel:${JSON.stringify({ chunk: chunkName })}\n`
    );
    aliases[`${virtualId}/${chunkName}`] = toCanonicalPosixRelativeImport(
      projectRoot,
      chunkSentinel
    );
  }

  const prevDepFiles = Array.isArray(prevCachedEntry?.report?.dep_files)
    ? prevCachedEntry.report.dep_files
    : Array.isArray(prevCachedEntry?.lastDepFiles)
      ? prevCachedEntry.lastDepFiles
      : [];

  try {
    if (report) {
      fs.writeFileSync(
        cacheFile,
        JSON.stringify({
          configKey,
          failed: false,
          report,
          depSnapshot: session.getDepSnapshot(),
        }),
        "utf8"
      );
    } else {
      fs.writeFileSync(
        cacheFile,
        JSON.stringify({
          configKey,
          failed: true,
          report: null,
          depSnapshot: null,
          lastDepFiles: prevDepFiles,
        }),
        "utf8"
      );
    }
  } catch {
    // Non-fatal: loader falls back to invoking cargo-mires directly if cache write fails.
  }

  // Detect out-of-root crates and Cargo path dependencies (e.g. monorepo `../shared`) so
  // Turbopack either receives a safe common-ancestor `root` automatically or skips out-of-root
  // `addDependency` calls with a clear one-time warning instead of failing routes with HTTP 500.
  const knownInputPaths = [resolvedCrateDir];
  if (typeof normalized.manifestPath === "string" && normalized.manifestPath.trim().length > 0) {
    const manifestAbs = resolveFrom(resolvedCrateDir, normalized.manifestPath.trim());
    knownInputPaths.push(manifestAbs, path.dirname(manifestAbs));
  }
  const activeDepFiles = Array.isArray(report?.dep_files) ? report.dep_files : prevDepFiles;
  for (const dep of activeDepFiles) {
    if (typeof dep === "string" && dep.length > 0) {
      knownInputPaths.push(path.resolve(dep));
    }
  }

  const configuredRoot =
    typeof rootContext.existingRoot === "string" && rootContext.existingRoot.trim().length > 0
      ? path.resolve(projectRoot, rootContext.existingRoot.trim())
      : null;
  const baselineRoot = configuredRoot ?? projectRoot;
  const outsidePaths = knownInputPaths.filter((p) => !isPathInsideOrEqualDir(baselineRoot, p));

  let autoRoot;
  let effectiveTurbopackRoot = baselineRoot;
  if (outsidePaths.length > 0) {
    // Include hoisted `node_modules/next` and enclosing JS workspace roots so auto-widening
    // `turbopack.root` never cuts off `next` or hoisted workspace dependencies above the app.
    const resolutionAnchors = collectNextResolutionAnchors(projectRoot);
    const suggestedRoot = commonAncestorDir([
      baselineRoot,
      ...outsidePaths,
      ...resolutionAnchors,
    ]);
    const safeSuggestedRoot =
      suggestedRoot && isSafeAutoTurbopackRoot(suggestedRoot, projectRoot) ? suggestedRoot : null;
    if (!configuredRoot && safeSuggestedRoot) {
      autoRoot = safeSuggestedRoot;
      effectiveTurbopackRoot = autoRoot;
    } else {
      const warnKey = `${configKey}\0${canonicalPath(baselineRoot)}\0${suggestedRoot ?? ""}`;
      if (!warnedOutOfRootConfigs.has(warnKey)) {
        warnedOutOfRootConfigs.add(warnKey);
        console.warn(
          formatOutOfRootWarning(
            baselineRoot,
            outsidePaths,
            safeSuggestedRoot,
            rootContext.hasOutputFileTracingRoot === true
          )
        );
      }
      effectiveTurbopackRoot = baselineRoot;
    }
  }

  const hasExplicitCargoMiresBin =
    (typeof normalized.cargoMiresBin === "string" && normalized.cargoMiresBin.trim().length > 0) ||
    (Array.isArray(normalized.cargoMiresBin) && normalized.cargoMiresBin.length > 0);
  const hasExplicitCargoMiresAlias =
    (typeof normalized.cargoMires === "string" && normalized.cargoMires.trim().length > 0) ||
    (Array.isArray(normalized.cargoMires) && normalized.cargoMires.length > 0);
  let effectiveCargoMiresBin;
  if (hasExplicitCargoMiresBin) {
    effectiveCargoMiresBin = normalized.cargoMiresBin;
  } else if (hasExplicitCargoMiresAlias) {
    effectiveCargoMiresBin = normalized.cargoMires;
  } else {
    const resolvedCli = resolveCargoMiresCommand({
      ...normalized,
      crateDir: resolvedCrateDir,
      projectRoot,
    });
    if (!resolvedCli.allowCargoFallback) {
      effectiveCargoMiresBin =
        resolvedCli.args.length > 0
          ? [resolvedCli.command, ...resolvedCli.args]
          : resolvedCli.command;
    }
  }

  const loaderOptions = compactDefined({
    crateDir: resolvedCrateDir,
    projectRoot,
    manifestPath: normalized.manifestPath,
    package: normalized.package,
    profile: resolvedProfile,
    outDir: effectiveOutDir,
    targetDir: normalized.targetDir,
    miresRoot: normalized.miresRoot,
    cargoMiresBin: effectiveCargoMiresBin,
    emitDts: normalized.emitDts,
    sourceMap: normalized.sourceMap,
    useClient: normalized.useClient,
    useClientDefault:
      normalized.useClient === undefined ? (normalized.useClientDefault ?? "auto") : undefined,
    cfgs: normalized.cfgs,
    runtime: normalized.runtime,
    shimModule: normalized.shimModule,
    discoverChunks: normalized.discoverChunks,
    sharedChunk: normalized.sharedChunk,
    boundaryChecks: normalized.boundaryChecks,
    features: normalized.features,
    allFeatures: normalized.allFeatures,
    noDefaultFeatures: normalized.noDefaultFeatures,
    lib: normalized.lib,
    bin: normalized.bin,
    chunks: normalized.chunks,
    reexport: normalized.reexport,
    panic: normalized.panic,
    panicFmt: normalized.panicFmt,
    ecmaTarget: normalized.ecmaTarget,
    devEsm: normalized.devEsm,
    extraArgs: normalized.extraArgs,
    env: normalized.env,
    cacheFile,
    configKey,
    turbopackRoot: effectiveTurbopackRoot,
  });

  let turbopackLoader = TURBOPACK_LOADER_PATH;
  if (!isPathInsideDir(projectRoot, TURBOPACK_LOADER_PATH)) {
    const localLoaderPath = path.join(cacheDir, "turbopack-loader.cjs");
    writeSentinelIfChanged(
      localLoaderPath,
      `module.exports = require(${JSON.stringify(TURBOPACK_LOADER_PATH)});\n`
    );
    turbopackLoader = toCanonicalPosixRelativeImport(projectRoot, localLoaderPath);
  }

  return {
    ...(autoRoot ? { root: autoRoot } : {}),
    resolveAlias: aliases,
    rules: {
      [`*${entrySuffix}`]: {
        loaders: [
          {
            loader: turbopackLoader,
            options: loaderOptions,
          },
        ],
      },
    },
  };
}

/**
 * Returns Next.js 15/16 `turbopack` config (`resolveAlias` + `rules`, plus `root` when a
 * monorepo crate or local Cargo path dependency lies outside `projectRoot`) backed by
 * `turbopack-loader.cjs`, giving live `.rs` / `Cargo.toml` dependency watching in Turbopack
 * for both `virtual:mires` and every `virtual:mires/<chunk>` without double-building on startup.
 */
export function getMiresTurbopackConfig(miresOptions = {}) {
  return buildMiresTurbopackConfig(miresOptions);
}

/**
 * Wraps a Next.js config (`next.config.mjs` / `next.config.ts`) to compile a Mires Rust crate
 * during `next dev` and `next build` with Turbopack or Webpack.
 */
export function withMires(nextConfig = {}, miresOptions = {}) {
  const userWebpack = typeof nextConfig.webpack === "function" ? nextConfig.webpack : null;
  const sessionsByKey = new Map();
  const normalized = normalizeNextMiresOptions(miresOptions);
  const effectiveOptions = {
    ...normalized,
    ...(normalized.useClient === undefined
      ? { useClientDefault: normalized.useClientDefault ?? "auto" }
      : {}),
  };

  if (process.env.TURBOPACK) {
    const turbo = nextConfig.turbopack ?? {};
    const id = normalizeVirtualId(effectiveOptions.virtualId, "next-plugin-mires");
    // Older scaffolds already installed their own aliases via getMiresTurbopackConfig.
    if (!Object.hasOwn(turbo.resolveAlias ?? {}, id)) {
      const hasTurboRoot = typeof turbo.root === "string" && turbo.root.trim().length > 0;
      const hasOutputFileTracingRoot =
        typeof nextConfig.outputFileTracingRoot === "string" &&
        nextConfig.outputFileTracingRoot.trim().length > 0;
      const existingRoot = hasTurboRoot
        ? turbo.root
        : hasOutputFileTracingRoot
          ? nextConfig.outputFileTracingRoot
          : null;
      const generated = buildMiresTurbopackConfig(effectiveOptions, {
        existingRoot,
        hasOutputFileTracingRoot,
      });
      nextConfig = {
        ...nextConfig,
        turbopack: {
          ...turbo,
          ...(generated.root && !existingRoot ? { root: generated.root } : {}),
          resolveAlias: { ...generated.resolveAlias, ...turbo.resolveAlias },
          rules: { ...generated.rules, ...turbo.rules },
        },
      };
    }
  }

  function getSharedSession(profile, projectRoot) {
    const key = `${profile}\0${projectRoot ?? ""}`;
    let session = sessionsByKey.get(key);
    if (!session) {
      session = createMiresBuildSession(
        {
          ...effectiveOptions,
          profile,
          projectRoot: effectiveOptions.projectRoot ?? projectRoot,
        },
        {
          label: "next-plugin-mires",
          defaultProfile: profile,
          dtsHeader: "// Auto-generated by unplugin-mires. Do not edit manually.",
        }
      );
      sessionsByKey.set(key, session);
    }
    return session;
  }

  return {
    ...nextConfig,
    webpack(config, context = {}) {
      // Skip Next.js's internal dev fallback client compiler (which emits
      // `fallback-build-manifest.json` for Next's error overlay and contains no Mires modules) so
      // Rust compile failures never suppress the overlay or break HMR recovery, while preserving
      // any user-supplied `webpack` hook.
      if (isNextDevFallbackWebpackConfig(config, context)) {
        return userWebpack ? userWebpack(config, context) : config;
      }

      const profile = effectiveOptions.profile ?? (context.dev ? "dev" : "release-speed");
      const projectRoot =
        effectiveOptions.projectRoot ??
        (typeof context.dir === "string" && context.dir.length > 0 ? context.dir : undefined);
      const session = getSharedSession(profile, projectRoot);

      if (context.dev === true && effectiveOptions.daemon !== false) {
        session.startDevDaemon();
      }

      if (!Array.isArray(config.plugins)) {
        config.plugins = [];
      }
      config.plugins.push(
        new MiresWebpackPlugin(
          {
            ...effectiveOptions,
            profile,
            projectRoot,
          },
          session
        )
      );

      return userWebpack ? userWebpack(config, context) : config;
    },
  };
}

/**
 * Curried helper for composing `withMires` with other Next.js config wrappers:
 * `export default createWithMires({ crateDir: "./rust" })(nextConfig);`
 */
export function createWithMires(miresOptions = {}) {
  return (nextConfig = {}) => withMires(nextConfig, miresOptions);
}

/**
 * Synchronously compiles the Mires crate and returns a POSIX-relative alias map suitable for
 * Next.js 15+ `turbopack.resolveAlias` (`{ "virtual:mires": "./target/mires/my_crate.mjs", ... }`).
 */
export function getMiresTurbopackAliases(miresOptions = {}) {
  const normalized = normalizeNextMiresOptions(miresOptions);
  const projectRoot = path.resolve(normalized.projectRoot ?? process.cwd());
  const virtualId = normalizeVirtualId(normalized.virtualId, "next-plugin-mires");
  const resolvedCrateDir = normalized.crateDir
    ? path.resolve(projectRoot, normalized.crateDir)
    : projectRoot;
  const effectiveOutDir = resolveTurbopackOutDir(
    projectRoot,
    resolvedCrateDir,
    normalized,
    virtualId
  );
  const session = createMiresBuildSession(
    {
      ...normalized,
      ...(normalized.useClient === undefined
        ? { useClientDefault: normalized.useClientDefault ?? "auto" }
        : {}),
      crateDir: resolvedCrateDir,
      projectRoot,
      ...(effectiveOutDir !== undefined ? { outDir: effectiveOutDir } : {}),
    },
    {
      label: "next-plugin-mires",
      defaultProfile:
        normalized.profile ?? (process.env.NODE_ENV === "production" ? "release-speed" : "dev"),
      dtsHeader: "// Auto-generated by unplugin-mires. Do not edit manually.",
    }
  );
  session.buildSync();
  const rawAliases = session.getVirtualAliases();
  const aliases = {};
  for (const [key, targetPath] of Object.entries(rawAliases)) {
    aliases[key] = toCanonicalPosixRelativeImport(projectRoot, targetPath);
  }
  return aliases;
}

export default withMires;
