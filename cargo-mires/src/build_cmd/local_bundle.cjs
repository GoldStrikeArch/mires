"use strict";

const crypto = require("crypto");
const fs = require("fs");
const path = require("path");
const Module = require("module");
const { pathToFileURL } = require("url");

const JS_RESERVED_WORDS = new Set([
  "arguments",
  "await",
  "break",
  "case",
  "catch",
  "class",
  "const",
  "continue",
  "debugger",
  "default",
  "delete",
  "do",
  "else",
  "enum",
  "eval",
  "export",
  "extends",
  "false",
  "finally",
  "for",
  "function",
  "if",
  "implements",
  "import",
  "in",
  "instanceof",
  "interface",
  "let",
  "new",
  "null",
  "package",
  "private",
  "protected",
  "public",
  "return",
  "static",
  "super",
  "switch",
  "this",
  "throw",
  "true",
  "try",
  "typeof",
  "var",
  "void",
  "while",
  "with",
  "yield",
]);

function isJsIdentName(name) {
  return typeof name === "string" && /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(name);
}

function isValidJsIdentifier(name) {
  return isJsIdentName(name) && !JS_RESERVED_WORDS.has(name);
}

const REGEX_PREFIX_KEYWORDS = new Set([
  "return",
  "case",
  "throw",
  "typeof",
  "void",
  "delete",
  "in",
  "instanceof",
  "new",
  "await",
  "yield",
  "else",
  "do",
  "export",
  "default",
]);

function isJsIdentStartChar(code) {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95 ||
    code === 36 ||
    code >= 0x80
  );
}

function isJsIdentPartChar(code) {
  return isJsIdentStartChar(code) || (code >= 48 && code <= 57);
}

function tryScanJsRegex(src, start) {
  let i = start + 1;
  const len = src.length;
  let inClass = false;
  while (i < len) {
    const ch = src[i];
    if (ch === "\\") {
      if (i + 1 >= len || src[i + 1] === "\n" || src[i + 1] === "\r") {
        return -1;
      }
      i += 2;
      continue;
    }
    if (ch === "\n" || ch === "\r") {
      return -1;
    }
    if (ch === "[") {
      inClass = true;
      i += 1;
      continue;
    }
    if (ch === "]") {
      inClass = false;
      i += 1;
      continue;
    }
    if (ch === "/" && !inClass) {
      i += 1;
      while (i < len && isJsIdentPartChar(src.charCodeAt(i))) {
        i += 1;
      }
      return i;
    }
    i += 1;
  }
  return -1;
}

function stripJsCommentsAndStrings(src) {
  let out = "";
  let i = 0;
  const len = src.length;
  let prevAllowsRegex = true;
  const tplStack = [];

  while (i < len) {
    if (tplStack.length > 0 && tplStack[tplStack.length - 1].kind === "text") {
      const ch = src[i];
      if (ch === "\\" && i + 1 < len) {
        if (src[i + 1] === "\n") out += "\n";
        i += 2;
        continue;
      }
      if (ch === "`") {
        tplStack.pop();
        out += " 0 ";
        prevAllowsRegex = false;
        i += 1;
        continue;
      }
      if (ch === "$" && i + 1 < len && src[i + 1] === "{") {
        tplStack.push({ kind: "interp", braces: 1 });
        out += " ";
        prevAllowsRegex = true;
        i += 2;
        continue;
      }
      if (ch === "\n") out += "\n";
      i += 1;
      continue;
    }

    const ch = src[i];
    if (ch === "/" && i + 1 < len && src[i + 1] === "/") {
      i += 2;
      while (i < len && src[i] !== "\n") i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && src[i + 1] === "*") {
      i += 2;
      while (i + 1 < len && !(src[i] === "*" && src[i + 1] === "/")) {
        if (src[i] === "\n") out += "\n";
        i += 1;
      }
      i += 2;
      continue;
    }
    if (ch === "/" && prevAllowsRegex) {
      const regexEnd = tryScanJsRegex(src, i);
      if (regexEnd !== -1) {
        out += " 0 ";
        prevAllowsRegex = false;
        i = regexEnd;
        continue;
      }
    }
    if (ch === '"' || ch === "'") {
      const quote = ch;
      out += " 0 ";
      i += 1;
      while (i < len) {
        const c = src[i];
        if (c === "\\" && i + 1 < len) {
          if (src[i + 1] === "\n") out += "\n";
          i += 2;
          continue;
        }
        if (c === quote) {
          i += 1;
          break;
        }
        if (c === "\n") out += "\n";
        i += 1;
      }
      prevAllowsRegex = false;
      continue;
    }
    if (ch === "`") {
      tplStack.push({ kind: "text" });
      out += " ";
      i += 1;
      continue;
    }
    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n") {
      out += ch;
      i += 1;
      continue;
    }
    const code = src.charCodeAt(i);
    if (isJsIdentStartChar(code)) {
      const start = i;
      i += 1;
      while (i < len && isJsIdentPartChar(src.charCodeAt(i))) i += 1;
      const ident = src.slice(start, i);
      out += ident;
      prevAllowsRegex = REGEX_PREFIX_KEYWORDS.has(ident);
      continue;
    }
    if (code >= 48 && code <= 57) {
      const start = i;
      i += 1;
      while (i < len && (isJsIdentPartChar(src.charCodeAt(i)) || src[i] === ".")) {
        i += 1;
      }
      out += src.slice(start, i);
      prevAllowsRegex = false;
      continue;
    }
    if (tplStack.length > 0 && tplStack[tplStack.length - 1].kind === "interp") {
      if (ch === "{") {
        tplStack[tplStack.length - 1].braces += 1;
      } else if (ch === "}") {
        tplStack[tplStack.length - 1].braces -= 1;
        if (tplStack[tplStack.length - 1].braces === 0) {
          tplStack.pop();
          out += " ";
          i += 1;
          continue;
        }
      }
    }
    if ((ch === "+" || ch === "-") && i + 1 < len && src[i + 1] === ch) {
      out += ch + ch;
      i += 2;
      continue;
    }
    out += ch;
    prevAllowsRegex = ch !== ")" && ch !== "]";
    i += 1;
  }
  return out;
}

function needsCjsFacade(filePath) {
  const lower = String(filePath || "").toLowerCase();
  if (lower.endsWith(".cjs")) {
    return true;
  }
  if (!lower.endsWith(".cts")) {
    return false;
  }
  let raw;
  try {
    raw = fs.readFileSync(filePath, "utf8");
  } catch {
    return true;
  }
  const stripped = stripJsCommentsAndStrings(raw);
  // TypeScript CJS syntax (`export = ...`) or explicit CommonJS assignments require a CJS facade.
  if (
    /(?:^|[\s;{}])export\s*=/.test(stripped) ||
    /\bmodule\.exports\b/.test(stripped) ||
    /(?:^|[^\w$.])exports\s*\.\s*[A-Za-z_$]/.test(stripped)
  ) {
    return true;
  }
  // `.cts` files authored with runtime ESM `export` declarations can be bundled directly by
  // esbuild/Rolldown without wrapping in a default-import CommonJS facade.
  const hasRuntimeEsmExport =
    /(?:^|[\s;])export\s+(?:default\b|async\s+function\b|function\b|class\b|const\b|let\b|var\b|enum\b|abstract\s+class\b|\*|\{)/.test(
      stripped
    );
  return !hasRuntimeEsmExport;
}

function decodeJsStringToken(raw) {
  if (raw.length < 2) return null;
  const quote = raw[0];
  let out = "";
  for (let i = 1; i < raw.length - 1; i += 1) {
    const ch = raw[i];
    if (ch !== "\\") {
      out += ch;
      continue;
    }
    i += 1;
    if (i >= raw.length - 1) return null;
    const esc = raw[i];
    if (esc === "n") out += "\n";
    else if (esc === "r") out += "\r";
    else if (esc === "t") out += "\t";
    else if (esc === "b") out += "\b";
    else if (esc === "f") out += "\f";
    else if (esc === "v") out += "\v";
    else if (esc === "0") out += "\0";
    else if (esc === "x" && i + 2 < raw.length - 1) {
      const hex = raw.slice(i + 1, i + 3);
      const val = parseInt(hex, 16);
      if (Number.isNaN(val)) return null;
      out += String.fromCharCode(val);
      i += 2;
    } else if (esc === "u") {
      if (raw[i + 1] === "{") {
        const close = raw.indexOf("}", i + 2);
        if (close === -1 || close >= raw.length - 1) return null;
        const val = parseInt(raw.slice(i + 2, close), 16);
        if (Number.isNaN(val)) return null;
        out += String.fromCodePoint(val);
        i = close;
      } else if (i + 4 < raw.length - 1) {
        const val = parseInt(raw.slice(i + 1, i + 5), 16);
        if (Number.isNaN(val)) return null;
        out += String.fromCharCode(val);
        i += 4;
      } else {
        return null;
      }
    } else if (esc === "\n") {
      // line continuation
    } else if (esc === "\r") {
      if (raw[i + 1] === "\n") i += 1;
    } else if (esc === quote || esc === "\\" || esc === "'" || esc === '"') {
      out += esc;
    } else {
      out += esc;
    }
  }
  return out;
}

function tokenizeJsForCjsExports(src) {
  const tokens = [];
  const len = src.length;
  let i = 0;
  let prevAllowsRegex = true;

  while (i < len) {
    const ch = src[i];
    if (ch === " " || ch === "\t" || ch === "\r" || ch === "\n") {
      i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && src[i + 1] === "/") {
      i += 2;
      while (i < len && src[i] !== "\n") i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && src[i + 1] === "*") {
      i += 2;
      while (i + 1 < len && !(src[i] === "*" && src[i + 1] === "/")) i += 1;
      i += 2;
      continue;
    }
    if (ch === "/" && prevAllowsRegex) {
      const regexEnd = tryScanJsRegex(src, i);
      if (regexEnd !== -1) {
        tokens.push({ kind: "other", value: "/" });
        prevAllowsRegex = false;
        i = regexEnd;
        continue;
      }
    }
    if (ch === '"' || ch === "'") {
      const start = i;
      const quote = ch;
      i += 1;
      while (i < len) {
        if (src[i] === "\\" && i + 1 < len) {
          i += 2;
          continue;
        }
        if (src[i] === quote) {
          i += 1;
          break;
        }
        i += 1;
      }
      const decoded = decodeJsStringToken(src.slice(start, i));
      tokens.push({ kind: "str", value: decoded });
      prevAllowsRegex = false;
      continue;
    }
    if (ch === "`") {
      i += 1;
      while (i < len) {
        if (src[i] === "\\" && i + 1 < len) {
          i += 2;
          continue;
        }
        if (src[i] === "`") {
          i += 1;
          break;
        }
        i += 1;
      }
      tokens.push({ kind: "other", value: "`" });
      prevAllowsRegex = false;
      continue;
    }
    const code = src.charCodeAt(i);
    if (isJsIdentStartChar(code)) {
      const start = i;
      i += 1;
      while (i < len && isJsIdentPartChar(src.charCodeAt(i))) i += 1;
      const ident = src.slice(start, i);
      tokens.push({ kind: "id", value: ident });
      prevAllowsRegex = REGEX_PREFIX_KEYWORDS.has(ident);
      continue;
    }
    if (code >= 48 && code <= 57) {
      i += 1;
      while (i < len && (isJsIdentPartChar(src.charCodeAt(i)) || src[i] === ".")) i += 1;
      tokens.push({ kind: "other", value: "0" });
      prevAllowsRegex = false;
      continue;
    }
    tokens.push({ kind: "p", value: ch });
    prevAllowsRegex = ch !== ")" && ch !== "]";
    i += 1;
  }
  return tokens;
}

function addCjsExportName(names, key) {
  if (typeof key === "string" && key.length > 0 && key !== "default") {
    names.add(key);
  }
}

function matchExportsTarget(tokens, idx) {
  const t0 = tokens[idx];
  if (!t0 || t0.kind !== "id") return -1;
  if (t0.value === "exports") return idx + 1;
  if (
    t0.value === "module" &&
    tokens[idx + 1]?.kind === "p" &&
    tokens[idx + 1].value === "." &&
    tokens[idx + 2]?.kind === "id" &&
    tokens[idx + 2].value === "exports"
  ) {
    return idx + 3;
  }
  return -1;
}

function matchRequireCall(tokens, idx) {
  if (
    tokens[idx]?.kind === "id" &&
    tokens[idx].value === "require" &&
    tokens[idx + 1]?.kind === "p" &&
    tokens[idx + 1].value === "(" &&
    tokens[idx + 2]?.kind === "str" &&
    typeof tokens[idx + 2].value === "string" &&
    tokens[idx + 3]?.kind === "p" &&
    tokens[idx + 3].value === ")"
  ) {
    return { spec: tokens[idx + 2].value, next: idx + 4 };
  }
  return null;
}

function collectCjsExportsFromFile(filePath, names, visited, depth) {
  if (depth >= 16) return;
  const real = realpathOrResolve(filePath);
  if (visited.has(real)) return;
  visited.add(real);
  let raw;
  try {
    raw = fs.readFileSync(real, "utf8");
  } catch {
    return;
  }
  const tokens = tokenizeJsForCjsExports(raw);

  const followRequire = (spec) => {
    if (!spec || (!spec.startsWith("./") && !spec.startsWith("../"))) return;
    const baseDir = path.dirname(real);
    const direct = path.resolve(baseDir, spec);
    const candidates = [direct, `${direct}.cjs`, `${direct}.js`, `${direct}.cts`];
    for (const cand of candidates) {
      try {
        if (fs.statSync(cand).isFile()) {
          collectCjsExportsFromFile(cand, names, visited, depth + 1);
          return;
        }
      } catch {
        // ignore missing candidate
      }
    }
  };

  // Accepts a pure transpiler-emitted forwarding getter body:
  // `() => IDENT(.IDENT|[STR])?` or `{ return IDENT(.IDENT|[STR])?;? }`
  // (matching Node's cjs-module-lexer safe getter subset so side-effecting or throwing getters
  // are never eagerly evaluated by an ESM facade).
  const isPureForwardingReturnBody = (openBraceIdx) => {
    if (tokens[openBraceIdx]?.kind !== "p" || tokens[openBraceIdx].value !== "{") return false;
    let k = openBraceIdx + 1;
    if (tokens[k]?.kind !== "id" || tokens[k].value !== "return") return false;
    k += 1;
    if (tokens[k]?.kind !== "id") return false;
    k += 1;
    if (tokens[k]?.kind === "p" && tokens[k].value === "." && tokens[k + 1]?.kind === "id") {
      k += 2;
    } else if (
      tokens[k]?.kind === "p" &&
      tokens[k].value === "[" &&
      tokens[k + 1]?.kind === "str" &&
      tokens[k + 2]?.kind === "p" &&
      tokens[k + 2].value === "]"
    ) {
      k += 3;
    }
    if (tokens[k]?.kind === "p" && tokens[k].value === ";") k += 1;
    return tokens[k]?.kind === "p" && tokens[k].value === "}";
  };

  const isPureForwardingGetterValue = (valIdx) => {
    let k = valIdx;
    if (tokens[k]?.kind === "id" && tokens[k].value === "function") {
      k += 1;
      if (tokens[k]?.kind === "id") k += 1;
      if (
        tokens[k]?.kind === "p" &&
        tokens[k].value === "(" &&
        tokens[k + 1]?.kind === "p" &&
        tokens[k + 1].value === ")"
      ) {
        return isPureForwardingReturnBody(k + 2);
      }
      return false;
    }
    if (
      tokens[k]?.kind === "p" &&
      tokens[k].value === "(" &&
      tokens[k + 1]?.kind === "p" &&
      tokens[k + 1].value === ")" &&
      tokens[k + 2]?.kind === "p" &&
      tokens[k + 2].value === "=" &&
      tokens[k + 3]?.kind === "p" &&
      tokens[k + 3].value === ">"
    ) {
      const body = k + 4;
      if (tokens[body]?.kind === "p" && tokens[body].value === "{") {
        return isPureForwardingReturnBody(body);
      }
      if (tokens[body]?.kind === "id") {
        let m = body + 1;
        if (tokens[m]?.kind === "p" && tokens[m].value === "." && tokens[m + 1]?.kind === "id") {
          m += 2;
        } else if (
          tokens[m]?.kind === "p" &&
          tokens[m].value === "[" &&
          tokens[m + 1]?.kind === "str" &&
          tokens[m + 2]?.kind === "p" &&
          tokens[m + 2].value === "]"
        ) {
          m += 3;
        }
        return tokens[m]?.kind === "p" && (tokens[m].value === "," || tokens[m].value === "}");
      }
    }
    return false;
  };

  const isSafeCjsPropertyDescriptor = (openBraceIdx) => {
    if (tokens[openBraceIdx]?.kind !== "p" || tokens[openBraceIdx].value !== "{") return false;
    let idx = openBraceIdx + 1;
    let depth = 0;
    let expectKey = true;
    let hasValue = false;
    let hasGet = false;
    let hasUnsafeGet = false;
    let hasSet = false;
    while (idx < tokens.length) {
      const tok = tokens[idx];
      if (tok.kind === "p" && tok.value === "}" && depth === 0) break;
      if (tok.kind === "p" && (tok.value === "{" || tok.value === "(" || tok.value === "[")) {
        depth += 1;
        expectKey = false;
        idx += 1;
        continue;
      }
      if (tok.kind === "p" && (tok.value === "}" || tok.value === ")" || tok.value === "]")) {
        depth = Math.max(0, depth - 1);
        idx += 1;
        continue;
      }
      if (tok.kind === "p" && tok.value === "," && depth === 0) {
        expectKey = true;
        idx += 1;
        continue;
      }
      if (depth === 0 && expectKey) {
        const keyName = tok.kind === "id" || tok.kind === "str" ? tok.value : null;
        const next = tokens[idx + 1];
        if (keyName === "value" && next?.kind === "p" && next.value === ":") {
          hasValue = true;
        } else if (keyName === "set" && next?.kind === "p" && (next.value === ":" || next.value === "(")) {
          hasSet = true;
        } else if (keyName === "get") {
          hasGet = true;
          if (next?.kind === "p" && next.value === "(") {
            if (
              !(
                tokens[idx + 2]?.kind === "p" &&
                tokens[idx + 2].value === ")" &&
                isPureForwardingReturnBody(idx + 3)
              )
            ) {
              hasUnsafeGet = true;
            }
          } else if (next?.kind === "p" && next.value === ":") {
            if (!isPureForwardingGetterValue(idx + 2)) {
              hasUnsafeGet = true;
            }
          } else {
            hasUnsafeGet = true;
          }
        }
        expectKey = false;
      }
      idx += 1;
    }
    return (hasValue && !hasGet && !hasSet) || (hasGet && !hasUnsafeGet && !hasSet);
  };

  const scanObjectLiteral = (startIdx, isDefineProperties = false) => {
    let idx = startIdx;
    let braceDepth = 0;
    let expectKey = true;
    while (idx < tokens.length) {
      const tok = tokens[idx];
      if (tok.kind === "p" && tok.value === "}" && braceDepth === 0) {
        return idx + 1;
      }
      if (tok.kind === "p" && (tok.value === "{" || tok.value === "(" || tok.value === "[")) {
        braceDepth += 1;
        expectKey = false;
        idx += 1;
        continue;
      }
      if (tok.kind === "p" && (tok.value === "}" || tok.value === ")" || tok.value === "]")) {
        braceDepth = Math.max(0, braceDepth - 1);
        idx += 1;
        continue;
      }
      if (tok.kind === "p" && tok.value === "," && braceDepth === 0) {
        expectKey = true;
        idx += 1;
        continue;
      }
      if (braceDepth === 0 && expectKey) {
        if (
          !isDefineProperties &&
          tok.kind === "p" &&
          tok.value === "." &&
          tokens[idx + 1]?.kind === "p" &&
          tokens[idx + 1].value === "." &&
          tokens[idx + 2]?.kind === "p" &&
          tokens[idx + 2].value === "."
        ) {
          const req = matchRequireCall(tokens, idx + 3);
          if (req) {
            followRequire(req.spec);
            idx = req.next;
            expectKey = false;
            continue;
          }
        }
        let keyIdx = idx;
        let isAccessor = false;
        if (
          tokens[keyIdx]?.kind === "id" &&
          (tokens[keyIdx].value === "async" ||
            tokens[keyIdx].value === "get" ||
            tokens[keyIdx].value === "set") &&
          tokens[keyIdx + 1] &&
          !(
            tokens[keyIdx + 1].kind === "p" &&
            (tokens[keyIdx + 1].value === ":" ||
              tokens[keyIdx + 1].value === "," ||
              tokens[keyIdx + 1].value === "}" ||
              tokens[keyIdx + 1].value === "(")
          )
        ) {
          if (tokens[keyIdx].value === "get" || tokens[keyIdx].value === "set") {
            isAccessor = true;
          }
          keyIdx += 1;
        }
        if (tokens[keyIdx]?.kind === "p" && tokens[keyIdx].value === "*") {
          keyIdx += 1;
        }
        const keyTok = tokens[keyIdx];
        const nextTok = tokens[keyIdx + 1];
        if (
          !isAccessor &&
          keyTok &&
          (keyTok.kind === "id" || keyTok.kind === "str") &&
          nextTok?.kind === "p" &&
          (nextTok.value === ":" ||
            nextTok.value === "," ||
            nextTok.value === "}" ||
            nextTok.value === "(")
        ) {
          if (!isDefineProperties || (nextTok.value === ":" && isSafeCjsPropertyDescriptor(keyIdx + 2))) {
            addCjsExportName(names, keyTok.value);
          }
          idx = keyIdx + 1;
          expectKey = false;
          continue;
        }
        expectKey = false;
      }
      idx += 1;
    }
    return idx;
  };

  const scanAssignSources = (startIdx) => {
    let idx = startIdx;
    let parenDepth = 0;
    let atArgStart = true;
    while (idx < tokens.length) {
      const tok = tokens[idx];
      if (tok.kind === "p" && tok.value === ")" && parenDepth === 0) {
        return idx + 1;
      }
      if (tok.kind === "p" && tok.value === "{" && parenDepth === 0 && atArgStart) {
        idx = scanObjectLiteral(idx + 1);
        atArgStart = false;
        continue;
      }
      if (parenDepth === 0 && atArgStart) {
        const req = matchRequireCall(tokens, idx);
        if (req) {
          followRequire(req.spec);
          idx = req.next;
          atArgStart = false;
          continue;
        }
      }
      if (tok.kind === "p" && (tok.value === "(" || tok.value === "[" || tok.value === "{")) {
        parenDepth += 1;
        atArgStart = false;
      } else if (tok.kind === "p" && (tok.value === ")" || tok.value === "]" || tok.value === "}")) {
        parenDepth = Math.max(0, parenDepth - 1);
        atArgStart = false;
      } else if (tok.kind === "p" && tok.value === "," && parenDepth === 0) {
        atArgStart = true;
      } else {
        atArgStart = false;
      }
      idx += 1;
    }
    return idx;
  };

  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok.kind !== "id") continue;

    // Handle TypeScript `__exportStar(require("./sub"), exports)` and `tslib_1.__exportStar(...)`.
    if (tok.value === "__exportStar" && tokens[i + 1]?.kind === "p" && tokens[i + 1].value === "(") {
      const req = matchRequireCall(tokens, i + 2);
      if (
        req &&
        tokens[req.next]?.kind === "p" &&
        tokens[req.next].value === ","
      ) {
        const afterTarget = matchExportsTarget(tokens, req.next + 1);
        if (afterTarget !== -1 && tokens[afterTarget]?.kind === "p" && tokens[afterTarget].value === ")") {
          followRequire(req.spec);
          continue;
        }
      }
    }

    const prevIsDot = i > 0 && tokens[i - 1].kind === "p" && tokens[i - 1].value === ".";
    if (prevIsDot) continue;

    if (tok.value === "exports" || tok.value === "module") {
      const afterTarget = matchExportsTarget(tokens, i);
      if (afterTarget === -1) continue;
      const t = tokens[afterTarget];
      if (
        t?.kind === "p" &&
        t.value === "." &&
        tokens[afterTarget + 1]?.kind === "id" &&
        tokens[afterTarget + 2]?.kind === "p" &&
        tokens[afterTarget + 2].value === "="
      ) {
        addCjsExportName(names, tokens[afterTarget + 1].value);
      } else if (
        t?.kind === "p" &&
        t.value === "[" &&
        tokens[afterTarget + 1]?.kind === "str" &&
        tokens[afterTarget + 2]?.kind === "p" &&
        tokens[afterTarget + 2].value === "]" &&
        tokens[afterTarget + 3]?.kind === "p" &&
        tokens[afterTarget + 3].value === "="
      ) {
        addCjsExportName(names, tokens[afterTarget + 1].value);
      } else if (tok.value === "module" && t?.kind === "p" && t.value === "=") {
        const rhs = afterTarget + 1;
        if (tokens[rhs]?.kind === "p" && tokens[rhs].value === "{") {
          scanObjectLiteral(rhs + 1);
        } else {
          const req = matchRequireCall(tokens, rhs);
          if (req) {
            followRequire(req.spec);
          } else if (
            tokens[rhs]?.kind === "id" &&
            tokens[rhs].value === "Object" &&
            tokens[rhs + 1]?.kind === "p" &&
            tokens[rhs + 1].value === "." &&
            tokens[rhs + 2]?.kind === "id" &&
            tokens[rhs + 2].value === "assign" &&
            tokens[rhs + 3]?.kind === "p" &&
            tokens[rhs + 3].value === "("
          ) {
            scanAssignSources(rhs + 4);
          }
        }
      }
    } else if (
      tok.value === "Object" &&
      tokens[i + 1]?.kind === "p" &&
      tokens[i + 1].value === "." &&
      tokens[i + 2]?.kind === "id" &&
      tokens[i + 3]?.kind === "p" &&
      tokens[i + 3].value === "("
    ) {
      const method = tokens[i + 2].value;
      const afterTarget = matchExportsTarget(tokens, i + 4);
      if (afterTarget === -1 || tokens[afterTarget]?.kind !== "p" || tokens[afterTarget].value !== ",") {
        continue;
      }
      const argIdx = afterTarget + 1;
      if (
        method === "defineProperty" &&
        tokens[argIdx]?.kind === "str" &&
        tokens[argIdx + 1]?.kind === "p" &&
        tokens[argIdx + 1].value === "," &&
        isSafeCjsPropertyDescriptor(argIdx + 2)
      ) {
        addCjsExportName(names, tokens[argIdx].value);
      } else if (
        method === "defineProperties" &&
        tokens[argIdx]?.kind === "p" &&
        tokens[argIdx].value === "{"
      ) {
        scanObjectLiteral(argIdx + 1, true);
      } else if (method === "assign") {
        scanAssignSources(argIdx);
      }
    }
  }
}

function extractStaticCjsExportNames(filePath) {
  const names = new Set();
  collectCjsExportsFromFile(filePath, names, new Set(), 0);
  return Array.from(names).sort();
}

const CJS_FACADE_NAMESPACE = "mires-cjs-facade";
const CJS_FACADE_PREFIX = `${CJS_FACADE_NAMESPACE}:`;

function prepareCjsFacades(entries) {
  const facadesByVirtualId = new Map();
  const facadesByVirtualPath = new Map();
  const facadesByRolldownId = new Map();
  const preparedEntries = [];

  for (const entry of entries) {
    const requested = Array.isArray(entry.namedExports) ? entry.namedExports : [];
    const namespaceImport = Boolean(entry.namespaceImport);
    const origRealPath = realpathOrResolve(entry.inputPath);

    if (!needsCjsFacade(entry.inputPath)) {
      preparedEntries.push({
        ...entry,
        effectiveInputPath: entry.inputPath,
        virtualFacade: null,
        origRealPath,
      });
      continue;
    }

    const exportNames = new Set();
    for (const bindingName of requested) {
      if (typeof bindingName === "string" && bindingName.length > 0 && bindingName !== "default") {
        exportNames.add(bindingName);
      }
    }
    if (namespaceImport) {
      for (const discovered of extractStaticCjsExportNames(entry.inputPath)) {
        if (discovered !== "default") {
          exportNames.add(discovered);
        }
      }
    }

    if (exportNames.size === 0) {
      preparedEntries.push({
        ...entry,
        effectiveInputPath: entry.inputPath,
        virtualFacade: null,
        origRealPath,
      });
      continue;
    }

    const sortedNames = Array.from(exportNames).sort();
    const safeName = String(entry.name || "entry").replace(/[^A-Za-z0-9_-]/g, "_");
    const digest = crypto
      .createHash("sha256")
      .update(`${safeName}\0${sortedNames.join(",")}`)
      .digest("hex")
      .slice(0, 12);
    const virtualPath = `${safeName}-${digest}.facade.mjs`;
    const virtualId = `${CJS_FACADE_PREFIX}${virtualPath}`;
    const rolldownId = `\0${virtualId}`;
    const importSpec = `./${path.basename(origRealPath)}`;
    const usedBindings = new Set(sortedNames.filter((n) => isValidJsIdentifier(n)));
    let cjsIdent = "__mires_cjs";
    if (usedBindings.has(cjsIdent)) {
      let idx = 0;
      while (usedBindings.has(`__mires_cjs_${idx}`)) idx += 1;
      cjsIdent = `__mires_cjs_${idx}`;
    }
    usedBindings.add(cjsIdent);
    const identNames = [];
    const specialNames = [];
    for (const name of sortedNames) {
      if (isValidJsIdentifier(name)) identNames.push(name);
      else specialNames.push(name);
    }
    const facadeLines = [
      `import ${cjsIdent} from ${JSON.stringify(importSpec)};`,
      `export default ${cjsIdent};`,
    ];
    if (identNames.length > 0) {
      facadeLines.push(`export const { ${identNames.join(", ")} } = ${cjsIdent};`);
    }
    let nextSpecialIdx = 0;
    for (const special of specialNames) {
      let local;
      do {
        local = `__mires_cjs_exp_${nextSpecialIdx}`;
        nextSpecialIdx += 1;
      } while (usedBindings.has(local));
      usedBindings.add(local);
      const lit = JSON.stringify(special);
      facadeLines.push(`const ${local} = ${cjsIdent}[${lit}];`);
      if (isJsIdentName(special)) {
        facadeLines.push(`export { ${local} as ${special} };`);
      } else {
        facadeLines.push(`export { ${local} as ${lit} };`);
      }
    }
    facadeLines.push("");
    const facadeSource = facadeLines.join("\n");

    const virtualFacade = {
      virtualId,
      virtualPath,
      rolldownId,
      importSpec,
      source: facadeSource,
      origRealPath,
      entryName: entry.name,
    };
    facadesByVirtualId.set(virtualId, virtualFacade);
    facadesByVirtualPath.set(virtualPath, virtualFacade);
    facadesByRolldownId.set(rolldownId, virtualFacade);
    preparedEntries.push({
      ...entry,
      effectiveInputPath: virtualId,
      virtualFacade,
      origRealPath,
    });
  }

  return {
    preparedEntries,
    facadesByVirtualId,
    facadesByVirtualPath,
    facadesByRolldownId,
    cleanup() {},
  };
}

const NODE_BUILTINS = new Set([
  "assert",
  "async_hooks",
  "buffer",
  "child_process",
  "cluster",
  "console",
  "constants",
  "crypto",
  "dgram",
  "diagnostics_channel",
  "dns",
  "domain",
  "events",
  "fs",
  "http",
  "http2",
  "https",
  "inspector",
  "module",
  "net",
  "os",
  "path",
  "perf_hooks",
  "process",
  "punycode",
  "querystring",
  "readline",
  "repl",
  "stream",
  "string_decoder",
  "sys",
  "test",
  "timers",
  "tls",
  "trace_events",
  "tty",
  "url",
  "util",
  "v8",
  "vm",
  "wasi",
  "worker_threads",
  "zlib",
]);

const RESOLVE_EXTENSIONS = [
  ".tsx",
  ".ts",
  ".mts",
  ".cts",
  ".jsx",
  ".js",
  ".mjs",
  ".cjs",
  ".json",
];

function fail(message) {
  process.stderr.write(`${message}\n`);
  process.exit(2);
}

function toPosix(filePath) {
  return filePath.replace(/\\/g, "/");
}

function realpathOrResolve(p) {
  const abs = path.resolve(p);
  try {
    return fs.realpathSync(abs);
  } catch {
    return abs;
  }
}

function isWithinRoot(targetPath, rootPath) {
  const normTarget = realpathOrResolve(targetPath);
  const normRoot = realpathOrResolve(rootPath);
  if (normTarget === normRoot) return true;
  const rel = path.relative(normRoot, normTarget);
  return Boolean(rel) && !rel.startsWith("..") && !path.isAbsolute(rel);
}

function isInsideNodeModules(filePath) {
  const parts = toPosix(filePath).split("/");
  return parts.includes("node_modules");
}

function isWithinAllowedRoots(filePath, allowedRoots) {
  for (const root of allowedRoots) {
    if (isWithinRoot(filePath, root)) return true;
  }
  return false;
}

function stripJsonc(text) {
  let out = "";
  let i = 0;
  const len = text.length;
  let inString = false;
  while (i < len) {
    const ch = text[i];
    if (inString) {
      out += ch;
      if (ch === "\\" && i + 1 < len) {
        out += text[i + 1];
        i += 2;
        continue;
      }
      if (ch === '"') {
        inString = false;
      }
      i += 1;
      continue;
    }
    if (ch === '"') {
      inString = true;
      out += ch;
      i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && text[i + 1] === "/") {
      i += 2;
      while (i < len && text[i] !== "\n") i += 1;
      continue;
    }
    if (ch === "/" && i + 1 < len && text[i + 1] === "*") {
      i += 2;
      while (i + 1 < len && !(text[i] === "*" && text[i + 1] === "/")) {
        if (text[i] === "\n") out += "\n";
        i += 1;
      }
      i += 2;
      continue;
    }
    out += ch;
    i += 1;
  }
  // Strip trailing commas outside string literals.
  let cleaned = "";
  inString = false;
  for (let j = 0; j < out.length; j += 1) {
    const ch = out[j];
    if (inString) {
      cleaned += ch;
      if (ch === "\\" && j + 1 < out.length) {
        cleaned += out[j + 1];
        j += 1;
        continue;
      }
      if (ch === '"') inString = false;
      continue;
    }
    if (ch === '"') {
      inString = true;
      cleaned += ch;
      continue;
    }
    if (ch === ",") {
      let k = j + 1;
      while (k < out.length && /\s/.test(out[k])) k += 1;
      if (k < out.length && (out[k] === "}" || out[k] === "]")) {
        continue;
      }
    }
    cleaned += ch;
  }
  return cleaned;
}

function readJsoncFile(filePath) {
  try {
    const raw = fs.readFileSync(filePath, "utf8");
    const stripped = raw.charCodeAt(0) === 0xfeff ? raw.slice(1) : raw;
    return JSON.parse(stripJsonc(stripped));
  } catch {
    return null;
  }
}

function resolveRefConfigPath(baseDir, refPath) {
  if (typeof refPath !== "string" || !refPath.trim()) return null;
  const full = path.resolve(baseDir, refPath);
  if (fs.existsSync(full) && fs.statSync(full).isFile()) return full;
  if (fs.existsSync(`${full}.json`) && fs.statSync(`${full}.json`).isFile()) {
    return `${full}.json`;
  }
  const nested = path.join(full, "tsconfig.json");
  if (fs.existsSync(nested) && fs.statSync(nested).isFile()) return nested;
  return null;
}

function extractTsConfigExtends(doc) {
  if (!doc || typeof doc !== "object") return [];
  if (typeof doc.extends === "string") return [doc.extends];
  if (Array.isArray(doc.extends)) {
    return doc.extends.filter((item) => typeof item === "string");
  }
  return [];
}

function loadMergedTsConfigData(configPath, activeStack = new Set()) {
  const resolved = path.resolve(configPath);
  if (activeStack.has(resolved)) return null;
  activeStack.add(resolved);
  try {
    const doc = readJsoncFile(resolved);
    if (!doc || typeof doc !== "object") return null;
    const dir = path.dirname(resolved);
    let mergedBaseUrl = null;
    let mergedPaths = null;
    let pathsBaseDir = dir;

    for (const extRaw of extractTsConfigExtends(doc)) {
      if (!extRaw.startsWith(".")) continue;
      const parentPath = resolveRefConfigPath(dir, extRaw);
      if (!parentPath) continue;
      const parentData = loadMergedTsConfigData(parentPath, activeStack);
      if (!parentData) continue;
      if (parentData.baseUrl) {
        mergedBaseUrl = parentData.baseUrl;
        pathsBaseDir = parentData.baseUrl;
      }
      if (parentData.paths && Object.keys(parentData.paths).length > 0) {
        mergedPaths = { ...(mergedPaths || {}), ...parentData.paths };
        if (!mergedBaseUrl) {
          pathsBaseDir = parentData.pathsBaseDir;
        }
      }
    }

    const opts =
      doc.compilerOptions && typeof doc.compilerOptions === "object"
        ? doc.compilerOptions
        : null;
    if (opts) {
      if (typeof opts.baseUrl === "string" && opts.baseUrl.trim()) {
        mergedBaseUrl = path.resolve(dir, opts.baseUrl);
        pathsBaseDir = mergedBaseUrl;
      }
      if (opts.paths && typeof opts.paths === "object") {
        const nextPaths = { ...(mergedPaths || {}) };
        for (const [pattern, targets] of Object.entries(opts.paths)) {
          if (Array.isArray(targets)) {
            nextPaths[pattern] = { baseDir: dir, targets };
          }
        }
        mergedPaths = nextPaths;
        if (!mergedBaseUrl) {
          pathsBaseDir = dir;
        }
      }
    }

    return {
      path: resolved,
      dir,
      doc,
      baseUrl: mergedBaseUrl,
      paths: mergedPaths,
      pathsBaseDir,
    };
  } finally {
    activeStack.delete(resolved);
  }
}

function hasPathOptions(data) {
  if (!data) return false;
  return Boolean(
    (data.paths && Object.keys(data.paths).length > 0) || data.baseUrl
  );
}

function discoverTsConfig(tsconfigDirs, explicitPath) {
  if (explicitPath && fs.existsSync(explicitPath)) {
    return loadMergedTsConfigData(explicitPath);
  }
  let rootPath = null;
  for (const dir of tsconfigDirs || []) {
    if (!dir) continue;
    const candidate = path.join(dir, "tsconfig.json");
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      rootPath = candidate;
      break;
    }
  }
  if (!rootPath) return null;

  const root = loadMergedTsConfigData(rootPath);
  if (!root) return null;
  const rootHasEmptyFiles =
    Array.isArray(root.doc.files) && root.doc.files.length === 0;
  if (hasPathOptions(root) && !rootHasEmptyFiles) {
    return root;
  }

  // Honor Vite-style project references (e.g. tsconfig.json with `files: []` referencing `tsconfig.app.json`).
  const refs = [];
  const seen = new Set([root.path]);
  const queue = [root];
  while (queue.length > 0) {
    const cur = queue.shift();
    const rawRefs = Array.isArray(cur.doc.references) ? cur.doc.references : [];
    for (const ref of rawRefs) {
      if (!ref || typeof ref.path !== "string") continue;
      const refPath = resolveRefConfigPath(cur.dir, ref.path);
      if (!refPath || seen.has(refPath)) continue;
      seen.add(refPath);
      const refData = loadMergedTsConfigData(refPath);
      if (!refData) continue;
      refs.push(refData);
      queue.push(refData);
    }
  }

  const isAppRef = (c) => path.basename(c.path).toLowerCase() === "tsconfig.app.json";
  return (
    refs.find((c) => isAppRef(c) && hasPathOptions(c)) ||
    refs.find((c) => hasPathOptions(c)) ||
    refs.find((c) => isAppRef(c)) ||
    refs[0] ||
    root
  );
}

function resolveFileWithExtensions(candidatePath) {
  if (fs.existsSync(candidatePath) && fs.statSync(candidatePath).isFile()) {
    return candidatePath;
  }
  const ext = path.extname(candidatePath).toLowerCase();
  const tsFallbacks =
    ext === ".js"
      ? [".ts", ".tsx"]
      : ext === ".jsx"
        ? [".tsx", ".ts"]
        : ext === ".mjs"
          ? [".mts", ".ts", ".tsx"]
          : ext === ".cjs"
            ? [".cts", ".ts"]
            : [];
  if (tsFallbacks.length > 0) {
    const stem = candidatePath.slice(0, -ext.length);
    for (const fallbackExt of tsFallbacks) {
      const alt = `${stem}${fallbackExt}`;
      if (fs.existsSync(alt) && fs.statSync(alt).isFile()) {
        return alt;
      }
    }
  }
  for (const extOpt of RESOLVE_EXTENSIONS) {
    const withExt = `${candidatePath}${extOpt}`;
    if (fs.existsSync(withExt) && fs.statSync(withExt).isFile()) {
      return withExt;
    }
  }
  if (fs.existsSync(candidatePath) && fs.statSync(candidatePath).isDirectory()) {
    for (const extOpt of RESOLVE_EXTENSIONS) {
      const idx = path.join(candidatePath, `index${extOpt}`);
      if (fs.existsSync(idx) && fs.statSync(idx).isFile()) {
        return idx;
      }
    }
  }
  return null;
}

function isNodeModulesOrDtsTarget(target) {
  if (typeof target !== "string") return true;
  const norm = toPosix(target);
  const lower = norm.toLowerCase();
  if (lower.endsWith(".d.ts") || lower.endsWith(".d.mts") || lower.endsWith(".d.cts")) {
    return true;
  }
  return norm.split("/").includes("node_modules");
}

function getOrderedMatchingTsConfigEntries(specifier, tsConfig) {
  if (!tsConfig || !tsConfig.paths) return [];
  const matches = [];
  for (const [pattern, rawEntry] of Object.entries(tsConfig.paths)) {
    const targets = Array.isArray(rawEntry)
      ? rawEntry
      : rawEntry && Array.isArray(rawEntry.targets)
        ? rawEntry.targets
        : null;
    const baseDir =
      rawEntry && typeof rawEntry.baseDir === "string"
        ? rawEntry.baseDir
        : tsConfig.pathsBaseDir || tsConfig.dir;
    if (!targets) continue;
    const starIdx = pattern.indexOf("*");
    if (starIdx === -1) {
      if (specifier !== pattern) continue;
      matches.push({
        tier: 0,
        staticLen: pattern.length,
        pattern,
        wildcard: null,
        baseDir,
        targets,
      });
    } else {
      const prefix = pattern.slice(0, starIdx);
      const suffix = pattern.slice(starIdx + 1);
      if (
        specifier.length < prefix.length + suffix.length ||
        !specifier.startsWith(prefix) ||
        !specifier.endsWith(suffix)
      ) {
        continue;
      }
      matches.push({
        tier: pattern === "*" ? 2 : 1,
        staticLen: prefix.length + suffix.length,
        pattern,
        wildcard: specifier.slice(prefix.length, specifier.length - suffix.length),
        baseDir,
        targets,
      });
    }
  }
  matches.sort(
    (a, b) =>
      a.tier - b.tier ||
      b.staticLen - a.staticLen ||
      (a.pattern < b.pattern ? -1 : a.pattern > b.pattern ? 1 : 0)
  );
  return matches;
}

function matchesTsConfigPathPattern(specifier, tsConfig) {
  for (const entry of getOrderedMatchingTsConfigEntries(specifier, tsConfig)) {
    if (entry.pattern === "*") {
      continue;
    }
    const hasLocalTarget = entry.targets.some((t) => !isNodeModulesOrDtsTarget(t));
    if (!hasLocalTarget) {
      continue;
    }
    return entry.pattern;
  }
  return null;
}

function matchTsConfigPath(specifier, tsConfig) {
  if (!tsConfig || !tsConfig.paths) return null;
  for (const entry of getOrderedMatchingTsConfigEntries(specifier, tsConfig)) {
    const baseDir = tsConfig.baseUrl || entry.baseDir || tsConfig.dir;
    for (const target of entry.targets) {
      if (isNodeModulesOrDtsTarget(target)) continue;
      const mapped =
        entry.wildcard !== null ? target.replace("*", entry.wildcard) : target;
      const full = path.resolve(baseDir, mapped);
      const found = resolveFileWithExtensions(full);
      if (found && !isNodeModulesOrDtsTarget(found)) return found;
    }
  }
  return null;
}

function isExactNodeBuiltinForBaseUrl(spec) {
  if (spec.startsWith("node:")) return true;
  if (typeof Module.isBuiltin === "function") {
    return Module.isBuiltin(spec);
  }
  return !spec.includes("/") && NODE_BUILTINS.has(spec);
}

function matchTsConfigBaseUrl(specifier, tsConfig) {
  if (!tsConfig || !tsConfig.baseUrl) return null;
  if (
    typeof specifier !== "string" ||
    !specifier ||
    specifier.trim() !== specifier ||
    specifier.startsWith(".") ||
    specifier.startsWith("/") ||
    specifier.startsWith("\\") ||
    specifier.startsWith("#") ||
    specifier.startsWith("~") ||
    specifier.includes(":") ||
    specifier.includes("\\") ||
    isExactNodeBuiltinForBaseUrl(specifier)
  ) {
    return null;
  }
  const baseReal = realpathOrResolve(tsConfig.baseUrl);
  const full = path.resolve(baseReal, specifier);
  const relLex = path.relative(baseReal, full);
  if (!relLex || relLex.startsWith("..") || path.isAbsolute(relLex)) {
    return null;
  }
  const found = resolveFileWithExtensions(full);
  if (!found || isNodeModulesOrDtsTarget(found) || isInsideNodeModules(found)) {
    return null;
  }
  if (!isWithinRoot(found, baseReal)) {
    return null;
  }
  return found;
}

function findNearestPackageJsonName(filePath) {
  let cur = path.dirname(realpathOrResolve(filePath));
  while (true) {
    const pkgPath = path.join(cur, "package.json");
    if (fs.existsSync(pkgPath) && fs.statSync(pkgPath).isFile()) {
      try {
        const parsed = JSON.parse(fs.readFileSync(pkgPath, "utf8"));
        if (parsed && typeof parsed.name === "string" && parsed.name.trim()) {
          return { dir: realpathOrResolve(cur), name: parsed.name.trim() };
        }
      } catch {
        // ignore invalid package.json
      }
      return null;
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return null;
}

function isDeclaredOrInstalledPackage(specifier, declaredPackageSet, searchDirs) {
  const pkgName = extractNpmPackageName(specifier);
  if (!pkgName) return false;
  if (declaredPackageSet && declaredPackageSet.has(pkgName)) {
    return true;
  }
  return isResolvableInNodeModules(specifier, pkgName, searchDirs);
}

function isExternalSiblingPackageTarget(
  mappedPath,
  specifier,
  config,
  declaredPackageSet,
  nodeModulesSearchDirs
) {
  const pkgName = extractNpmPackageName(specifier);
  if (!pkgName) return false;
  if (!isDeclaredOrInstalledPackage(specifier, declaredPackageSet, nodeModulesSearchDirs)) {
    return false;
  }
  const mappedReal = realpathOrResolve(mappedPath);
  if (
    Array.isArray(config.allowedRoots) &&
    config.allowedRoots.length > 0 &&
    !isWithinAllowedRoots(mappedReal, config.allowedRoots)
  ) {
    return true;
  }
  const ownPkgDirs = Array.isArray(config.ownPackageDirs) ? config.ownPackageDirs : [];
  if (ownPkgDirs.length > 0 && !isWithinAllowedRoots(mappedReal, ownPkgDirs)) {
    return true;
  }
  const nearest = findNearestPackageJsonName(mappedReal);
  if (nearest && nearest.name === pkgName) {
    const isOwnPkg = ownPkgDirs.some((d) => realpathOrResolve(d) === nearest.dir);
    if (!isOwnPkg) {
      return true;
    }
  }
  return false;
}

function isNodeBuiltinSpecifier(spec) {
  if (spec.startsWith("node:")) return true;
  if (typeof Module.isBuiltin === "function" && Module.isBuiltin(spec)) {
    return true;
  }
  const head = spec.split("/")[0];
  return NODE_BUILTINS.has(head);
}

function isExplicitAliasOrNonPortable(spec) {
  const trimmed = spec.trim();
  if (!trimmed || trimmed !== spec || /\s/.test(trimmed)) return true;
  if (
    trimmed.startsWith("@/") ||
    trimmed.startsWith("@@/") ||
    trimmed === "~" ||
    trimmed.startsWith("~/") ||
    trimmed.startsWith("~~/") ||
    trimmed.startsWith("#") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("\\") ||
    trimmed.includes("\\")
  ) {
    return true;
  }
  const colonIdx = trimmed.indexOf(":");
  if (colonIdx !== -1) {
    const scheme = trimmed.slice(0, colonIdx);
    if (scheme.length === 1 && /^[A-Za-z]$/.test(scheme)) return true;
    if (
      !["node", "bun", "deno", "cloudflare", "http", "https", "data"].includes(
        scheme
      )
    ) {
      return true;
    }
  }
  return false;
}

function extractNpmPackageName(spec) {
  const trimmed = spec.trim();
  if (
    !trimmed ||
    trimmed.startsWith(".") ||
    trimmed.startsWith("/") ||
    trimmed.startsWith("#") ||
    trimmed.startsWith("~") ||
    trimmed.includes(":")
  ) {
    return null;
  }
  if (trimmed.startsWith("@")) {
    const parts = trimmed.split("/");
    if (parts.length < 2 || !parts[0] || parts[0] === "@" || !parts[1]) {
      return null;
    }
    return `${parts[0]}/${parts[1]}`;
  }
  const pkg = trimmed.split("/")[0];
  return pkg || null;
}

function isResolvableInNodeModules(spec, pkgName, searchDirs) {
  for (const dir of searchDirs) {
    if (!dir) continue;
    try {
      const req = Module.createRequire(path.join(dir, "package.json"));
      try {
        req.resolve(spec);
        return true;
      } catch {
        // Fallback to resolving `<pkg>/package.json` for ESM-only or subpath-exported packages.
      }
      if (pkgName) {
        try {
          req.resolve(`${pkgName}/package.json`);
          return true;
        } catch {
          // Walk up ancestor node_modules manually in case `exports` hides `./package.json`.
        }
        let cur = path.resolve(dir);
        while (true) {
          const pkgDir = path.join(cur, "node_modules", ...pkgName.split("/"));
          if (fs.existsSync(pkgDir) && fs.statSync(pkgDir).isDirectory()) {
            return true;
          }
          const parent = path.dirname(cur);
          if (parent === cur) break;
          cur = parent;
        }
      }
    } catch {
      // Ignore unresolvable anchor directory.
    }
  }
  return false;
}

function tryLoadFromAnchor(anchorPath, pkgName) {
  try {
    const req = Module.createRequire(anchorPath);
    return { mod: req(pkgName), resolvedPath: null };
  } catch (err) {
    if (err && err.code === "ERR_REQUIRE_ESM") {
      try {
        const req = Module.createRequire(anchorPath);
        const resolved = req.resolve(pkgName);
        return { mod: null, resolvedPath: resolved };
      } catch {
        return null;
      }
    }
    if (
      err &&
      [
        "MODULE_NOT_FOUND",
        "ERR_PACKAGE_PATH_NOT_EXPORTED",
        "ERR_PACKAGE_IMPORT_NOT_DEFINED",
      ].includes(err.code)
    ) {
      return null;
    }
    throw err;
  }
}

async function resolvePackageApi(pkgName, searchDirs, validator) {
  const anchors = [];
  for (const dir of searchDirs || []) {
    if (!dir) continue;
    const abs = path.resolve(dir);
    anchors.push(path.join(abs, "package.json"));
    // Also inspect `vite`'s dependency context for strict pnpm node_modules layouts.
    try {
      const req = Module.createRequire(path.join(abs, "package.json"));
      const vitePkg = req.resolve("vite/package.json");
      anchors.push(vitePkg);
    } catch {
      // Vite not installed at this anchor.
    }
  }

  const seen = new Set();
  for (const anchor of anchors) {
    if (seen.has(anchor)) continue;
    seen.add(anchor);
    const loaded = tryLoadFromAnchor(anchor, pkgName);
    if (!loaded) continue;
    let api = loaded.mod;
    if (!api && loaded.resolvedPath) {
      api = await import(pathToFileURL(loaded.resolvedPath).href);
    }
    if (api && validator(api)) {
      return api;
    }
  }
  return null;
}

function buildImportChain(entryMap, adjacency, startTarget) {
  // BFS from all entry points to find shortest chain to `startTarget`.
  const queue = [];
  const visited = new Set();
  for (const [entryRealPath, label] of entryMap.entries()) {
    queue.push({ node: entryRealPath, chain: [label] });
    visited.add(entryRealPath);
  }
  while (queue.length > 0) {
    const { node, chain } = queue.shift();
    const neighbors = adjacency.get(node);
    if (!neighbors) continue;
    for (const edge of neighbors) {
      if (edge.target === startTarget || edge.specifier === startTarget) {
        return [...chain, edge.specifier];
      }
      if (edge.target && !visited.has(edge.target)) {
        visited.add(edge.target);
        queue.push({
          node: edge.target,
          chain: [...chain, edge.label || edge.specifier],
        });
      }
    }
  }
  return [startTarget];
}

function validateExternalSpecifiers({
  externalEdges,
  entryMap,
  adjacency,
  tsConfig,
  searchDirs,
  declaredPackages,
}) {
  const errors = [];
  const reported = new Set();
  const tsconfigPath = tsConfig ? tsConfig.path : null;
  const declaredPackageSet = new Set(Array.isArray(declaredPackages) ? declaredPackages : []);
  const nodeModulesSearchDirs = [
    ...(Array.isArray(searchDirs) ? searchDirs : []),
    ...(tsConfig && tsConfig.dir ? [tsConfig.dir] : []),
  ];

  for (const { specifier, importer } of externalEdges) {
    if (specifier.startsWith("./") || specifier.startsWith("../")) {
      continue;
    }
    if (isNodeBuiltinSpecifier(specifier)) {
      continue;
    }
    if (
      specifier.startsWith("bun:") ||
      specifier.startsWith("deno:") ||
      specifier.startsWith("cloudflare:") ||
      specifier.startsWith("http:") ||
      specifier.startsWith("https:") ||
      specifier.startsWith("data:")
    ) {
      continue;
    }
    const key = `${importer || ""}::${specifier}`;
    if (reported.has(key)) continue;

    const chain = buildImportChain(entryMap, adjacency, specifier);
    const chainStr = chain.join(" -> ");

    const matchedPattern = matchesTsConfigPathPattern(specifier, tsConfig);
    if (matchedPattern) {
      if (!isDeclaredOrInstalledPackage(specifier, declaredPackageSet, nodeModulesSearchDirs)) {
        reported.add(key);
        errors.push(
          `unresolved tsconfig path alias \`${specifier}\` (matched \`${matchedPattern}\` in \`${tsconfigPath}\`, import chain: ${chainStr}): no target file exists.`
        );
        continue;
      }
    }

    if (isExplicitAliasOrNonPortable(specifier)) {
      reported.add(key);
      const tsHint = tsconfigPath
        ? ` (checked tsconfig \`${tsconfigPath}\`)`
        : " (no `tsconfig.json` found)";
      errors.push(
        `unresolved path alias or non-portable import \`${specifier}\` (import chain: ${chainStr})${tsHint}; configure \`compilerOptions.paths\` in \`tsconfig.json\` (or \`tsconfig.app.json\`) or use a relative import.`
      );
      continue;
    }

    const pkgName = extractNpmPackageName(specifier);
    if (!pkgName) {
      reported.add(key);
      errors.push(
        `invalid external import specifier \`${specifier}\` (import chain: ${chainStr}).`
      );
      continue;
    }
  }

  if (errors.length > 0) {
    fail(
      `cannot compile local assets for --npm due to unresolved alias or non-portable import(s):\n${errors
        .map((e) => `  - ${e}`)
        .join("\n")}`
    );
  }
}

function validateInputBoundaries({
  inputFiles,
  allowedRoots,
  entryMap,
  adjacency,
  ignoredPaths,
}) {
  if (!allowedRoots || allowedRoots.length === 0) return;
  const escaped = [];
  for (const absInput of inputFiles) {
    if (ignoredPaths && ignoredPaths.has(absInput)) continue;
    if (isInsideNodeModules(absInput)) continue;
    if (!isWithinAllowedRoots(absInput, allowedRoots)) {
      const chain = buildImportChain(entryMap, adjacency, realpathOrResolve(absInput));
      escaped.push(
        `local asset \`${absInput}\` escapes enclosing project/workspace boundary (import chain: ${chain.join(
          " -> "
        )})`
      );
    }
  }
  if (escaped.length > 0) {
    fail(
      `cannot compile local assets for --npm: path traversal outside project/workspace:\n${escaped
        .map((e) => `  - ${e}`)
        .join("\n")}`
    );
  }
}

async function bundleWithEsbuild(esbuild, config, tsConfig, facadeState) {
  const absOutDir = realpathOrResolve(path.resolve(config.outDir));
  const outParentDir = path.dirname(absOutDir);
  const entryPoints = {};
  const entryByKey = new Map();
  const entryMap = new Map();
  const declaredPackageSet = new Set(
    Array.isArray(config.declaredPackages) ? config.declaredPackages : []
  );

  for (const entry of facadeState.preparedEntries) {
    entryPoints[entry.name] = entry.effectiveInputPath;
    const label =
      (entry.specifiers && entry.specifiers[0]) || path.basename(entry.inputPath);
    if (entry.virtualFacade) {
      entryByKey.set(entry.virtualFacade.virtualId, entry.name);
      entryMap.set(entry.virtualFacade.virtualId, label);
    } else {
      const effReal = realpathOrResolve(entry.effectiveInputPath);
      entryByKey.set(effReal, entry.name);
      entryMap.set(effReal, label);
    }
    entryByKey.set(entry.origRealPath, entry.name);
    entryMap.set(entry.origRealPath, label);
  }

  let result;
  try {
    const nodeModulesSearchDirs = [
      ...(Array.isArray(config.searchDirs) ? config.searchDirs : []),
      ...(tsConfig && tsConfig.dir ? [tsConfig.dir] : []),
    ];
    const esbuildPlugins = [];
    if (facadeState.facadesByVirtualId.size > 0) {
      esbuildPlugins.push({
        name: "mires-cjs-facade",
        setup(build) {
          build.onResolve({ filter: /^mires-cjs-facade:/ }, (args) => {
            const facade = facadeState.facadesByVirtualId.get(args.path);
            if (!facade) return null;
            return {
              path: facade.virtualPath,
              namespace: CJS_FACADE_NAMESPACE,
            };
          });
          build.onLoad({ filter: /.*/, namespace: CJS_FACADE_NAMESPACE }, (args) => {
            const facade = facadeState.facadesByVirtualPath.get(args.path);
            if (!facade) return null;
            return {
              contents: facade.source,
              loader: "js",
              resolveDir: path.dirname(facade.origRealPath),
            };
          });
        },
      });
    }
    if (tsConfig && (tsConfig.paths || tsConfig.baseUrl)) {
      esbuildPlugins.push({
        name: "mires-tsconfig-resolve",
        setup(build) {
          build.onResolve({ filter: /^[^./\\]/ }, (args) => {
            if (args.path.startsWith(CJS_FACADE_PREFIX)) {
              return null;
            }
            const mappedByPath = matchTsConfigPath(args.path, tsConfig);
            if (mappedByPath) {
              if (
                isExternalSiblingPackageTarget(
                  mappedByPath,
                  args.path,
                  config,
                  declaredPackageSet,
                  nodeModulesSearchDirs
                )
              ) {
                return { path: args.path, external: true };
              }
              return { path: mappedByPath };
            }
            if (
              matchesTsConfigPathPattern(args.path, tsConfig) &&
              isDeclaredOrInstalledPackage(args.path, declaredPackageSet, nodeModulesSearchDirs)
            ) {
              return { path: args.path, external: true };
            }
            const mappedByBaseUrl = matchTsConfigBaseUrl(args.path, tsConfig);
            if (mappedByBaseUrl) {
              if (
                isExternalSiblingPackageTarget(
                  mappedByBaseUrl,
                  args.path,
                  config,
                  declaredPackageSet,
                  nodeModulesSearchDirs
                )
              ) {
                return { path: args.path, external: true };
              }
              if (
                !Array.isArray(config.allowedRoots) ||
                config.allowedRoots.length === 0 ||
                isWithinAllowedRoots(mappedByBaseUrl, config.allowedRoots)
              ) {
                return { path: mappedByBaseUrl };
              }
            }
            return null;
          });
        },
      });
    }
    const buildOptions = {
      entryPoints,
      bundle: true,
      splitting: true,
      format: "esm",
      jsx: "automatic",
      packages: "external",
      outdir: absOutDir,
      outExtension: { ".js": ".mjs" },
      chunkNames: "chunk-[name]-[hash]",
      entryNames: "[name]",
      absWorkingDir: outParentDir,
      metafile: true,
      write: true,
      logLevel: "silent",
      ...(esbuildPlugins.length > 0 ? { plugins: esbuildPlugins } : {}),
    };
    if (tsConfig && tsConfig.path) {
      buildOptions.tsconfig = tsConfig.path;
    }
    result = await esbuild.build(buildOptions);
  } catch (err) {
    if (err && Array.isArray(err.errors) && err.errors.length > 0) {
      const formatted = err.errors
        .map((e) => {
          const loc =
            e.location && e.location.file
              ? `${e.location.file}:${e.location.line}:${e.location.column}: `
              : "";
          return `  - ${loc}${e.text}`;
        })
        .join("\n");
      fail(`esbuild failed while compiling local assets:\n${formatted}`);
    }
    fail(`esbuild failed while compiling local assets: ${err && err.message ? err.message : String(err)}`);
  }

  const metafile = result && result.metafile;
  if (!metafile || !metafile.outputs) {
    fail("esbuild completed without returning a metafile");
  }

  const adjacency = new Map();
  const inputFiles = [];
  const externalFromInputs = [];

  for (const [relInput, info] of Object.entries(metafile.inputs || {})) {
    const virtualFacade = facadeState.facadesByVirtualId.get(relInput);
    const nodeKey = virtualFacade
      ? relInput
      : realpathOrResolve(path.resolve(outParentDir, relInput));
    if (virtualFacade) {
      inputFiles.push(virtualFacade.origRealPath);
    } else {
      inputFiles.push(nodeKey);
    }
    const edges = [];
    for (const imp of info.imports || []) {
      if (imp.external) {
        const spec = imp.original || imp.path;
        edges.push({ target: spec, specifier: spec, label: spec });
        externalFromInputs.push({ specifier: spec, importer: nodeKey });
      } else if (imp.path) {
        const targetFacade = facadeState.facadesByVirtualId.get(imp.path);
        const targetKey = targetFacade
          ? imp.path
          : realpathOrResolve(path.resolve(outParentDir, imp.path));
        edges.push({
          target: targetKey,
          specifier: imp.original || imp.path,
          label: imp.original || path.basename(targetKey),
        });
      }
    }
    adjacency.set(nodeKey, edges);
  }

  validateInputBoundaries({
    inputFiles,
    allowedRoots: config.allowedRoots,
    entryMap,
    adjacency,
    ignoredPaths: null,
  });

  const emittedFiles = [];
  const cssFiles = [];
  const entryOutputs = {};
  const externalImports = new Set();
  const runtimeExternalEdges = [];

  for (const [rawOutKey, outInfo] of Object.entries(metafile.outputs)) {
    const relOut = toPosix(rawOutKey).replace(/^\.\//, "");
    emittedFiles.push(relOut);
    if (relOut.endsWith(".css")) {
      cssFiles.push(relOut);
    }
    if (outInfo.entryPoint) {
      const entryName =
        entryByKey.get(outInfo.entryPoint) ||
        entryByKey.get(realpathOrResolve(path.resolve(outParentDir, outInfo.entryPoint)));
      if (entryName) {
        // Prefer `.mjs`/`.js` output as the JS entry mapping over sidecar `.css`.
        if (!entryOutputs[entryName] || !relOut.endsWith(".css")) {
          entryOutputs[entryName] = relOut;
        }
      }
    }
    for (const imp of outInfo.imports || []) {
      if (!imp.external) continue;
      if (imp.path.startsWith("./") || imp.path.startsWith("../")) continue;
      externalImports.add(imp.path);
      runtimeExternalEdges.push({ specifier: imp.path, importer: relOut });
    }
  }

  // Validate every runtime external import that survived into emitted outputs.
  validateExternalSpecifiers({
    externalEdges: runtimeExternalEdges,
    entryMap,
    adjacency,
    tsConfig,
    searchDirs: config.searchDirs,
    declaredPackages: config.declaredPackages,
  });

  emittedFiles.sort();
  cssFiles.sort();
  inputFiles.sort();

  return {
    bundler: "esbuild",
    entryOutputs,
    emittedFiles,
    cssFiles,
    externalImports: Array.from(externalImports).sort(),
    inputFiles: Array.from(new Set(inputFiles)).sort(),
  };
}

async function bundleWithRolldown(rolldownApi, config, tsConfig, facadeState) {
  const rolldownFn =
    typeof rolldownApi.rolldown === "function"
      ? rolldownApi.rolldown
      : typeof rolldownApi.default === "function"
      ? rolldownApi.default
      : null;
  if (!rolldownFn) {
    fail("resolved `rolldown` module does not export a callable `rolldown()` function");
  }

  const absOutDir = realpathOrResolve(path.resolve(config.outDir));
  const outParentDir = path.dirname(absOutDir);
  const outSubDirRel = toPosix(path.relative(outParentDir, absOutDir));
  const input = {};
  const entryMap = new Map();
  const entryNameByKey = new Map();
  const declaredPackageSet = new Set(
    Array.isArray(config.declaredPackages) ? config.declaredPackages : []
  );
  const nodeModulesSearchDirs = [
    ...(Array.isArray(config.searchDirs) ? config.searchDirs : []),
    ...(tsConfig && tsConfig.dir ? [tsConfig.dir] : []),
  ];

  for (const entry of facadeState.preparedEntries) {
    input[entry.name] = entry.effectiveInputPath;
    const label =
      (entry.specifiers && entry.specifiers[0]) || path.basename(entry.inputPath);
    if (entry.virtualFacade) {
      entryNameByKey.set(entry.virtualFacade.virtualId, entry.name);
      entryNameByKey.set(entry.virtualFacade.rolldownId, entry.name);
      entryMap.set(entry.virtualFacade.virtualId, label);
      entryMap.set(entry.virtualFacade.rolldownId, label);
    } else {
      const effReal = realpathOrResolve(entry.effectiveInputPath);
      entryNameByKey.set(effReal, entry.name);
      entryMap.set(effReal, label);
    }
    entryNameByKey.set(entry.origRealPath, entry.name);
    entryMap.set(entry.origRealPath, label);
  }

  const adjacency = new Map();
  const recordEdge = (importer, edge) => {
    const key = facadeState.facadesByRolldownId.has(importer)
      ? importer
      : realpathOrResolve(importer);
    if (!adjacency.has(key)) adjacency.set(key, []);
    adjacency.get(key).push(edge);
  };

  const miresPlugin = {
    name: "mires-local-assets",
    resolveId(source, importer) {
      const entryFacade = facadeState.facadesByVirtualId.get(source);
      if (entryFacade) {
        return entryFacade.rolldownId;
      }
      if (importer) {
        const importerFacade = facadeState.facadesByRolldownId.get(importer);
        if (importerFacade && source === importerFacade.importSpec) {
          recordEdge(importer, {
            target: importerFacade.origRealPath,
            specifier: source,
            label: source,
          });
          return importerFacade.origRealPath;
        }
      }
      if (!importer) return null;
      if (
        source.startsWith("./") ||
        source.startsWith("../") ||
        path.isAbsolute(source)
      ) {
        const candidate = path.resolve(path.dirname(importer), source);
        const resolved = resolveFileWithExtensions(candidate);
        if (resolved) {
          recordEdge(importer, {
            target: realpathOrResolve(resolved),
            specifier: source,
            label: source,
          });
        }
        return null;
      }
      const mappedByPath = matchTsConfigPath(source, tsConfig);
      if (mappedByPath) {
        if (
          isExternalSiblingPackageTarget(
            mappedByPath,
            source,
            config,
            declaredPackageSet,
            nodeModulesSearchDirs
          )
        ) {
          recordEdge(importer, { target: source, specifier: source, label: source });
          return { id: source, external: true };
        }
        recordEdge(importer, {
          target: realpathOrResolve(mappedByPath),
          specifier: source,
          label: source,
        });
        return mappedByPath;
      }
      const mappedByBaseUrl = matchTsConfigBaseUrl(source, tsConfig);
      if (mappedByBaseUrl) {
        if (
          isExternalSiblingPackageTarget(
            mappedByBaseUrl,
            source,
            config,
            declaredPackageSet,
            nodeModulesSearchDirs
          )
        ) {
          recordEdge(importer, { target: source, specifier: source, label: source });
          return { id: source, external: true };
        }
        if (
          !Array.isArray(config.allowedRoots) ||
          config.allowedRoots.length === 0 ||
          isWithinAllowedRoots(mappedByBaseUrl, config.allowedRoots)
        ) {
          recordEdge(importer, {
            target: realpathOrResolve(mappedByBaseUrl),
            specifier: source,
            label: source,
          });
          return mappedByBaseUrl;
        }
      }
      recordEdge(importer, { target: source, specifier: source, label: source });
      return { id: source, external: true };
    },
    load(id) {
      const facade = facadeState.facadesByRolldownId.get(id);
      if (facade) {
        return facade.source;
      }
      return null;
    },
  };

  let bundle = null;
  let generated;
  try {
    const rolldownOpts = {
      input,
      cwd: outParentDir,
      transform: { jsx: { runtime: "automatic" } },
      checks: { configurationFieldConflict: false },
      plugins: [miresPlugin],
    };
    if (tsConfig && tsConfig.path) {
      rolldownOpts.tsconfig = tsConfig.path;
    }
    bundle = await rolldownFn(rolldownOpts);
    generated = await bundle.write({
      dir: absOutDir,
      format: "esm",
      entryFileNames: "[name].mjs",
      chunkFileNames: "chunk-[name]-[hash].mjs",
      assetFileNames: "[name][extname]",
    });
  } catch (err) {
    fail(
      `rolldown failed while compiling local assets: ${
        err && err.message ? err.message : String(err)
      }`
    );
  } finally {
    if (bundle && typeof bundle.close === "function") {
      try {
        await bundle.close();
      } catch {
        // Ignore close errors after bundle write.
      }
    }
  }

  const emittedFiles = [];
  const cssFiles = [];
  const entryOutputs = {};
  const externalImports = new Set();
  const runtimeExternalEdges = [];
  const inputFiles = new Set();

  for (const entry of facadeState.preparedEntries) {
    inputFiles.add(entry.origRealPath);
  }

  const outputItems = (generated && generated.output) || [];
  const emittedFileNames = new Set(
    outputItems
      .map((item) =>
        item && typeof item.fileName === "string" ? toPosix(item.fileName) : ""
      )
      .filter(Boolean)
  );

  for (const item of outputItems) {
    const relOut = toPosix(path.posix.join(outSubDirRel, toPosix(item.fileName)));
    emittedFiles.push(relOut);
    if (relOut.endsWith(".css")) {
      cssFiles.push(relOut);
    }
    if (item.type === "chunk") {
      if (item.isEntry) {
        const entryName =
          item.name ||
          (item.facadeModuleId &&
            (entryNameByKey.get(item.facadeModuleId) ||
              entryNameByKey.get(realpathOrResolve(item.facadeModuleId))));
        if (entryName) {
          entryOutputs[entryName] = relOut;
        }
      }
      for (const modId of Object.keys(item.modules || {})) {
        if (
          !modId.startsWith("\0") &&
          !modId.startsWith(CJS_FACADE_PREFIX) &&
          fs.existsSync(modId)
        ) {
          inputFiles.add(realpathOrResolve(modId));
        }
      }
      const allImports = [
        ...(item.imports || []),
        ...(item.dynamicImports || []),
      ];
      for (const imp of allImports) {
        const normalizedImp = toPosix(imp);
        if (
          normalizedImp.startsWith("./") ||
          normalizedImp.startsWith("../") ||
          emittedFileNames.has(normalizedImp) ||
          emittedFileNames.has(normalizedImp.replace(/^\.\//, ""))
        ) {
          continue;
        }
        externalImports.add(imp);
        runtimeExternalEdges.push({ specifier: imp, importer: relOut });
      }
    }
  }

  validateInputBoundaries({
    inputFiles: Array.from(inputFiles),
    allowedRoots: config.allowedRoots,
    entryMap,
    adjacency,
    ignoredPaths: null,
  });

  validateExternalSpecifiers({
    externalEdges: runtimeExternalEdges,
    entryMap,
    adjacency,
    tsConfig,
    searchDirs: config.searchDirs,
    declaredPackages: config.declaredPackages,
  });

  emittedFiles.sort();
  cssFiles.sort();

  return {
    bundler: "rolldown",
    entryOutputs,
    emittedFiles,
    cssFiles,
    externalImports: Array.from(externalImports).sort(),
    inputFiles: Array.from(inputFiles).sort(),
  };
}

async function main() {
  const configArg = process.argv[2];
  if (!configArg) {
    fail("local_bundle.cjs requires a JSON config path argument");
  }
  let config;
  try {
    config = JSON.parse(fs.readFileSync(configArg, "utf8"));
  } catch (err) {
    fail(`failed to read local_bundle config \`${configArg}\`: ${err.message}`);
  }

  if (!Array.isArray(config.entries) || config.entries.length === 0) {
    fail("local_bundle.cjs received no entries to compile");
  }

  fs.mkdirSync(config.outDir, { recursive: true });
  config.outDir = realpathOrResolve(path.resolve(config.outDir));

  const tsConfig = discoverTsConfig(
    config.tsconfigDirs || [],
    config.tsconfigPath || null
  );

  const facadeState = prepareCjsFacades(config.entries);
  try {
    const esbuild = await resolvePackageApi(
      "esbuild",
      config.searchDirs,
      (api) => typeof api.build === "function"
    );
    if (esbuild) {
      const out = await bundleWithEsbuild(esbuild, config, tsConfig, facadeState);
      process.stdout.write(`${JSON.stringify(out)}\n`);
      return;
    }

    const rolldown = await resolvePackageApi(
      "rolldown",
      config.searchDirs,
      (api) =>
        typeof api.rolldown === "function" || typeof api.default === "function"
    );
    if (rolldown) {
      const out = await bundleWithRolldown(rolldown, config, tsConfig, facadeState);
      process.stdout.write(`${JSON.stringify(out)}\n`);
      return;
    }

    fail(
      "cannot compile local TS/TSX/JSX assets for `--npm`: neither `esbuild` nor `rolldown` was found in project `node_modules`.\n" +
        "Install `esbuild` as a devDependency (`npm install -D esbuild`) or precompile local modules to plain `.mjs`."
    );
  } finally {
    facadeState.cleanup();
  }
}

main().catch((err) => {
  fail(err && err.stack ? err.stack : String(err));
});
