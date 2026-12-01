import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const DEFAULT_VIRTUAL_ID = "virtual:mires";
const DEFAULT_DEBOUNCE_MS = 100;
const DEFAULT_REFRESH_RUNTIME_ID = "/@react-refresh";
const REACT_JSX_RUNTIMES = new Set(["react/jsx-runtime", "react/jsx-dev-runtime"]);

const REGEX_PREFIX_KEYWORDS = new Set([
  "return",
  "case",
  "throw",
  "in",
  "of",
  "typeof",
  "void",
  "delete",
  "new",
  "yield",
  "await",
  "else",
  "do",
  "export",
  "default",
]);

const CONTINUATION_INFIX_KEYWORDS = new Set(["in", "instanceof"]);
const CONTINUATION_PREV_PUNCT = new Set([
  ",",
  "=",
  "+",
  "-",
  "*",
  "/",
  "%",
  "?",
  ":",
  "&",
  "|",
  "^",
  "!",
  "~",
  "<",
  ">",
  ".",
  "(",
  "[",
  "{",
]);
const CONTINUATION_NEXT_PUNCT = new Set([
  ",",
  ".",
  "?",
  ":",
  "+",
  "-",
  "*",
  "/",
  "%",
  "&",
  "|",
  "^",
  "<",
  ">",
  "=",
  "(",
  "[",
]);

function stripQuery(id) {
  const idx = id.indexOf("?");
  return idx === -1 ? id : id.slice(0, idx);
}

function normalizeVirtualId(raw) {
  const id = (raw ?? DEFAULT_VIRTUAL_ID).trim();
  if (!id) {
    throw new Error("vite-plugin-mires: `virtualId` must be a non-empty string");
  }
  return id.endsWith("/") ? id.slice(0, -1) : id;
}

function normalizeReactRefreshOption(raw) {
  const mode = raw === undefined ? "auto" : raw;
  if (mode !== "auto" && mode !== true && mode !== false) {
    throw new Error('vite-plugin-mires: `reactRefresh` must be `"auto"`, `true`, or `false`');
  }
  return mode;
}

function normalizeRefreshRuntimeId(raw) {
  if (raw === undefined) {
    return DEFAULT_REFRESH_RUNTIME_ID;
  }
  if (typeof raw !== "string" || raw.trim().length === 0) {
    throw new Error("vite-plugin-mires: `refreshRuntimeId` must be a non-empty string");
  }
  return raw.trim();
}

function isExistingFile(filePath) {
  try {
    return fs.statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function isPascalCaseIdentifier(name) {
  return typeof name === "string" && /^[A-Z][A-Za-z0-9_$]*$/.test(name);
}

function isValidIdentifier(name) {
  return typeof name === "string" && /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(name);
}

function isIdentStart(ch) {
  const c = ch.charCodeAt(0);
  return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c === 95 || c === 36;
}

function isIdentPart(ch) {
  const c = ch.charCodeAt(0);
  return (
    (c >= 65 && c <= 90) ||
    (c >= 97 && c <= 122) ||
    (c >= 48 && c <= 57) ||
    c === 95 ||
    c === 36
  );
}

function canStartRegex(prevToken) {
  if (!prevToken) {
    return true;
  }
  if (prevToken.type === "punct") {
    return (
      prevToken.value !== ")" &&
      prevToken.value !== "]" &&
      prevToken.value !== "++" &&
      prevToken.value !== "--"
    );
  }
  if (prevToken.type === "ident") {
    return REGEX_PREFIX_KEYWORDS.has(prevToken.value);
  }
  return false;
}

function tokenizeJs(code) {
  const tokens = [];
  const templateBraceStack = [];
  const len = code.length;
  let i = 0;
  let braceDepth = 0;
  let hadNewline = false;

  const pushToken = (type, value) => {
    tokens.push({ type, value, hadNewlineBefore: hadNewline });
    hadNewline = false;
  };

  const scanTemplateTail = () => {
    while (i < len) {
      const ch = code[i];
      if (ch === "\\") {
        i += 2;
        continue;
      }
      if (ch === "`") {
        i += 1;
        pushToken("literal", "template");
        return;
      }
      if (ch === "$" && i + 1 < len && code[i + 1] === "{") {
        i += 2;
        pushToken("literal", "template-head");
        templateBraceStack.push(braceDepth);
        braceDepth += 1;
        pushToken("punct", "{");
        return;
      }
      if (ch === "\n" || ch === "\r") {
        hadNewline = true;
      }
      i += 1;
    }
    pushToken("literal", "template");
  };

  while (i < len) {
    const ch = code[i];

    // Whitespace
    if (ch === " " || ch === "\t" || ch === "\v" || ch === "\f" || ch === "\uFEFF") {
      i += 1;
      continue;
    }
    if (ch === "\n" || ch === "\r" || ch === "\u2028" || ch === "\u2029") {
      hadNewline = true;
      i += 1;
      continue;
    }

    // Comments
    if (ch === "/" && i + 1 < len && code[i + 1] === "/") {
      i += 2;
      while (i < len && code[i] !== "\n" && code[i] !== "\r" && code[i] !== "\u2028" && code[i] !== "\u2029") {
        i += 1;
      }
      continue;
    }
    if (ch === "/" && i + 1 < len && code[i + 1] === "*") {
      i += 2;
      while (i < len) {
        if (code[i] === "*" && i + 1 < len && code[i + 1] === "/") {
          i += 2;
          break;
        }
        if (code[i] === "\n" || code[i] === "\r" || code[i] === "\u2028" || code[i] === "\u2029") {
          hadNewline = true;
        }
        i += 1;
      }
      continue;
    }

    // Strings
    if (ch === '"' || ch === "'") {
      const quote = ch;
      i += 1;
      while (i < len) {
        if (code[i] === "\\") {
          i += 2;
          continue;
        }
        if (code[i] === quote) {
          i += 1;
          break;
        }
        if (code[i] === "\n" || code[i] === "\r") {
          break;
        }
        i += 1;
      }
      pushToken("literal", "string");
      continue;
    }

    // Template literal start
    if (ch === "`") {
      i += 1;
      scanTemplateTail();
      continue;
    }

    // Regex literal vs division operator
    if (ch === "/") {
      const prev = tokens.length > 0 ? tokens[tokens.length - 1] : null;
      if (canStartRegex(prev)) {
        let j = i + 1;
        let inCharClass = false;
        let closed = false;
        while (j < len) {
          const rc = code[j];
          if (rc === "\n" || rc === "\r" || rc === "\u2028" || rc === "\u2029") {
            break;
          }
          if (rc === "\\") {
            if (j + 1 < len && code[j + 1] !== "\n" && code[j + 1] !== "\r") {
              j += 2;
              continue;
            }
            break;
          }
          if (rc === "[") {
            inCharClass = true;
          } else if (rc === "]") {
            inCharClass = false;
          } else if (rc === "/" && !inCharClass) {
            j += 1;
            while (j < len && isIdentPart(code[j])) {
              j += 1;
            }
            closed = true;
            break;
          }
          j += 1;
        }
        if (closed) {
          i = j;
          pushToken("literal", "regex");
          continue;
        }
      }
      i += 1;
      pushToken("punct", "/");
      continue;
    }

    // Identifiers and keywords
    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < len && isIdentPart(code[i])) {
        i += 1;
      }
      pushToken("ident", code.slice(start, i));
      continue;
    }

    // Numeric literals
    if ((ch >= "0" && ch <= "9") || (ch === "." && i + 1 < len && code[i + 1] >= "0" && code[i + 1] <= "9")) {
      i += 1;
      while (i < len && (isIdentPart(code[i]) || code[i] === ".")) {
        i += 1;
      }
      pushToken("literal", "number");
      continue;
    }

    // Track braces for template literal `${...}` resumption
    if (ch === "{") {
      braceDepth += 1;
      i += 1;
      pushToken("punct", "{");
      continue;
    }
    if (ch === "}") {
      braceDepth = Math.max(0, braceDepth - 1);
      i += 1;
      pushToken("punct", "}");
      if (
        templateBraceStack.length > 0 &&
        templateBraceStack[templateBraceStack.length - 1] === braceDepth
      ) {
        templateBraceStack.pop();
        scanTemplateTail();
      }
      continue;
    }

    // Distinguish `++` / `--` so postfix increment/decrement does not trigger regex scanning on `/`
    if ((ch === "+" || ch === "-") && i + 1 < len && code[i + 1] === ch) {
      i += 2;
      pushToken("punct", ch + ch);
      continue;
    }

    i += 1;
    pushToken("punct", ch);
  }

  return tokens;
}

/**
 * Extracts top-level exported PascalCase React component bindings from emitted ESM code.
 *
 * Returns `{ localName, exportName }` pairs in source order so `export { local as Exported }`
 * registers `local` under `"<moduleId> Exported"` while `export function App()` registers
 * `App` under `"<moduleId> App"`. Lowercase utility exports and `export { ... } from "..."`
 * re-exports are ignored.
 */
export function extractReactComponentExports(code) {
  if (typeof code !== "string" || code.length === 0) {
    return [];
  }

  const tokens = tokenizeJs(code);
  const results = [];
  const seen = new Set();

  const addComponent = (localName, exportName) => {
    if (!isValidIdentifier(localName)) {
      return;
    }
    const key = `${localName}\0${exportName}`;
    if (!seen.has(key)) {
      seen.add(key);
      results.push({ localName, exportName });
    }
  };

  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;

  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];

    if (tok.type === "punct") {
      if (tok.value === "{") braceDepth += 1;
      else if (tok.value === "}") braceDepth = Math.max(0, braceDepth - 1);
      else if (tok.value === "(") parenDepth += 1;
      else if (tok.value === ")") parenDepth = Math.max(0, parenDepth - 1);
      else if (tok.value === "[") bracketDepth += 1;
      else if (tok.value === "]") bracketDepth = Math.max(0, bracketDepth - 1);
      continue;
    }

    if (
      braceDepth !== 0 ||
      parenDepth !== 0 ||
      bracketDepth !== 0 ||
      tok.type !== "ident" ||
      tok.value !== "export"
    ) {
      continue;
    }

    const prevTok = i > 0 ? tokens[i - 1] : null;
    if (prevTok && prevTok.type === "punct" && prevTok.value === ".") {
      continue;
    }

    const t1 = tokens[i + 1];
    if (!t1) {
      break;
    }

    // 1. `export { local, inner as Exported, App as default }` (excluding `export { ... } from "..."`)
    if (t1.type === "punct" && t1.value === "{") {
      let closeIdx = i + 2;
      while (closeIdx < tokens.length && !(tokens[closeIdx].type === "punct" && tokens[closeIdx].value === "}")) {
        closeIdx += 1;
      }
      if (closeIdx >= tokens.length) {
        break;
      }
      const afterClose = tokens[closeIdx + 1];
      if (!afterClose || !(afterClose.type === "ident" && afterClose.value === "from")) {
        let k = i + 2;
        while (k < closeIdx) {
          const item = tokens[k];
          if (item.type === "punct" && item.value === ",") {
            k += 1;
            continue;
          }
          if (item.type === "ident") {
            let localName = item.value;
            let exportName = item.value;
            const next = tokens[k + 1];
            const alias = tokens[k + 2];
            if (
              k + 2 < closeIdx &&
              next &&
              next.type === "ident" &&
              next.value === "as" &&
              alias &&
              alias.type === "ident"
            ) {
              exportName = alias.value;
              k += 3;
            } else {
              k += 1;
            }
            if (exportName === "default") {
              if (
                isPascalCaseIdentifier(localName) ||
                (localName.startsWith("__mires_default$") &&
                  isPascalCaseIdentifier(localName.slice("__mires_default$".length)))
              ) {
                addComponent(localName, "default");
              }
            } else if (isPascalCaseIdentifier(exportName)) {
              addComponent(localName, exportName);
            }
            continue;
          }
          k += 1;
        }
      }
      i = closeIdx;
      continue;
    }

    // 2. `export default [async] function Name(...)`, `export default class Name`, `export default Name;`
    if (t1.type === "ident" && t1.value === "default") {
      let k = i + 2;
      if (
        tokens[k] &&
        tokens[k].type === "ident" &&
        tokens[k].value === "async" &&
        tokens[k + 1] &&
        !tokens[k + 1].hadNewlineBefore
      ) {
        k += 1;
      }
      const declTok = tokens[k];
      if (declTok && declTok.type === "ident" && (declTok.value === "function" || declTok.value === "class")) {
        const nameTok = tokens[k + 1];
        if (nameTok && nameTok.type === "ident" && isPascalCaseIdentifier(nameTok.value)) {
          addComponent(nameTok.value, nameTok.value);
        }
        continue;
      }
      const identTok = tokens[i + 2];
      const afterIdent = tokens[i + 3];
      if (
        identTok &&
        identTok.type === "ident" &&
        isPascalCaseIdentifier(identTok.value) &&
        (!afterIdent ||
          (afterIdent.type === "punct" && afterIdent.value === ";") ||
          afterIdent.hadNewlineBefore)
      ) {
        addComponent(identTok.value, "default");
      }
      continue;
    }

    // 3. `export [async] function Name(...)` / `export class Name`
    if (t1.type === "ident" && t1.value === "async") {
      const fnTok = tokens[i + 2];
      const nameTok = tokens[i + 3];
      if (
        fnTok &&
        fnTok.type === "ident" &&
        fnTok.value === "function" &&
        !fnTok.hadNewlineBefore &&
        nameTok &&
        nameTok.type === "ident" &&
        isPascalCaseIdentifier(nameTok.value)
      ) {
        addComponent(nameTok.value, nameTok.value);
      }
      continue;
    }

    if (t1.type === "ident" && (t1.value === "function" || t1.value === "class")) {
      const nameTok = tokens[i + 2];
      if (nameTok && nameTok.type === "ident" && isPascalCaseIdentifier(nameTok.value)) {
        addComponent(nameTok.value, nameTok.value);
      }
      continue;
    }

    // 4. `export const|let|var Counter = ...` (supports comma-separated declarations)
    if (t1.type === "ident" && (t1.value === "const" || t1.value === "let" || t1.value === "var")) {
      let j = i + 2;
      let dBrace = 0;
      let dParen = 0;
      let dBracket = 0;
      let expectingBinding = true;

      while (j < tokens.length) {
        const t = tokens[j];
        if (dBrace === 0 && dParen === 0 && dBracket === 0) {
          if (t.type === "punct" && t.value === ";") {
            break;
          }
          if (!expectingBinding && t.hadNewlineBefore) {
            const prev = tokens[j - 1];
            const prevContinues =
              prev && prev.type === "punct" && CONTINUATION_PREV_PUNCT.has(prev.value);
            const nextContinues =
              (t.type === "punct" && CONTINUATION_NEXT_PUNCT.has(t.value)) ||
              (t.type === "ident" && CONTINUATION_INFIX_KEYWORDS.has(t.value));
            if (!prevContinues && !nextContinues) {
              break;
            }
          }
          if (expectingBinding) {
            if (t.type === "ident") {
              if (isPascalCaseIdentifier(t.value)) {
                addComponent(t.value, t.value);
              }
              expectingBinding = false;
              j += 1;
              continue;
            }
            if (t.type === "punct" && (t.value === "{" || t.value === "[")) {
              expectingBinding = false;
            } else {
              break;
            }
          } else if (t.type === "punct" && t.value === ",") {
            expectingBinding = true;
            j += 1;
            continue;
          }
        }

        if (t.type === "punct") {
          if (t.value === "{") dBrace += 1;
          else if (t.value === "}") dBrace = Math.max(0, dBrace - 1);
          else if (t.value === "(") dParen += 1;
          else if (t.value === ")") dParen = Math.max(0, dParen - 1);
          else if (t.value === "[") dBracket += 1;
          else if (t.value === "]") dBracket = Math.max(0, dBracket - 1);
        }
        j += 1;
      }
    }
  }

  return results;
}

const MIRES_COMPONENT_FACTORY_RE = /__mires_component(?:\$h[0-9a-f]+)?$/;

/**
 * Extracts top-level zero-parameter `#[component]` factory functions (`...___mires_component$h...()`)
 * emitted by `mires-react-macro`.
 *
 * Invoking these factories inside `if (import.meta.hot)` eagerly initializes each component's
 * `js_once` wrapper and registers every internal and exported Rust component with React Fast
 * Refresh under its `module_path!()::Name` family ID before `performReactRefresh()` runs.
 */
export function extractMiresComponentFactories(code) {
  if (typeof code !== "string" || code.length === 0) {
    return [];
  }

  const tokens = tokenizeJs(code);
  const factories = [];
  const seen = new Set();

  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;

  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];

    if (tok.type === "punct") {
      if (tok.value === "{") braceDepth += 1;
      else if (tok.value === "}") braceDepth = Math.max(0, braceDepth - 1);
      else if (tok.value === "(") parenDepth += 1;
      else if (tok.value === ")") parenDepth = Math.max(0, parenDepth - 1);
      else if (tok.value === "[") bracketDepth += 1;
      else if (tok.value === "]") bracketDepth = Math.max(0, bracketDepth - 1);
      continue;
    }

    if (
      braceDepth !== 0 ||
      parenDepth !== 0 ||
      bracketDepth !== 0 ||
      tok.type !== "ident" ||
      tok.value !== "function"
    ) {
      continue;
    }

    const nameTok = tokens[i + 1];
    const openParen = tokens[i + 2];
    const closeParen = tokens[i + 3];
    const openBrace = tokens[i + 4];
    if (
      nameTok &&
      nameTok.type === "ident" &&
      isValidIdentifier(nameTok.value) &&
      MIRES_COMPONENT_FACTORY_RE.test(nameTok.value) &&
      openParen &&
      openParen.type === "punct" &&
      openParen.value === "(" &&
      closeParen &&
      closeParen.type === "punct" &&
      closeParen.value === ")" &&
      openBrace &&
      openBrace.type === "punct" &&
      openBrace.value === "{"
    ) {
      if (!seen.has(nameTok.value)) {
        seen.add(nameTok.value);
        factories.push(nameTok.value);
      }
    }
  }

  return factories;
}

/**
 * Appends a React Fast Refresh HMR registration and acceptance footer to an emitted ESM module.
 *
 * The entire footer — including its hoisted `import __miresRefreshRuntime from ...` declaration —
 * is placed strictly at the end of the file so original Rust source-map line and column mappings
 * suffer zero line shift.
 */
export function wrapWithReactRefresh(code, moduleId, options = {}) {
  const refreshRuntimeId = normalizeRefreshRuntimeId(options.refreshRuntimeId);
  const components = Array.isArray(options.components)
    ? options.components
    : extractReactComponentExports(code);
  const componentFactories = Array.isArray(options.componentFactories)
    ? options.componentFactories
    : extractMiresComponentFactories(code);

  const lines = [
    `import __miresRefreshRuntime from ${JSON.stringify(refreshRuntimeId)};`,
    "if (import.meta.hot) {",
    "  globalThis.__miresRefreshRegister = (type, id) => {",
    "    __miresRefreshRuntime.register(type, id);",
    "  };",
  ];

  for (const factoryName of componentFactories) {
    if (!isValidIdentifier(factoryName)) {
      continue;
    }
    lines.push(`  if (typeof ${factoryName} === "function") ${factoryName}();`);
  }

  for (const { localName, exportName } of components) {
    if (!isValidIdentifier(localName)) {
      continue;
    }
    const refreshId = `${moduleId} ${exportName}`;
    lines.push(
      `  if (typeof ${localName} === "function") __miresRefreshRuntime.register(${localName}, ${JSON.stringify(refreshId)});`
    );
  }

  lines.push(
    "  import.meta.hot.accept((__nextExports) => {",
    "    if (__nextExports) {",
    "      __miresRefreshRuntime.performReactRefresh();",
    "    }",
    "  });",
    "}",
    ""
  );

  const prefix = code.length === 0 || code.endsWith("\n") ? code : `${code}\n`;
  return `${prefix}${lines.join("\n")}`;
}

function buildReactRefreshPreambleScript(refreshRuntimeId) {
  return [
    '<script type="module">',
    `import RefreshRuntime from ${JSON.stringify(refreshRuntimeId)};`,
    "RefreshRuntime.injectIntoGlobalHook(window);",
    "window.$RefreshReg$ = () => {};",
    "window.$RefreshSig$ = () => (type) => type;",
    "window.__vite_plugin_react_preamble_installed__ = true;",
    "window.__miresRefreshRegister = (type, id) => {",
    "  RefreshRuntime.register(type, id);",
    "};",
    "</script>",
  ].join("\n");
}

function resolveFrom(baseDir, targetPath) {
  return path.isAbsolute(targetPath) ? path.normalize(targetPath) : path.resolve(baseDir, targetPath);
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

function isPathInsideDir(filePath, dirPath) {
  if (!dirPath) {
    return false;
  }
  const rel = path.relative(dirPath, filePath);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function parseJsonOutput(stdout) {
  const trimmed = stdout.trim();
  if (!trimmed) {
    throw new Error("cargo-mires build produced empty stdout (expected --message-format=json report)");
  }
  try {
    return JSON.parse(trimmed);
  } catch {
    // Fall back to scanning from the end for the final JSON line in case Cargo/build scripts
    // wrote informational lines to stdout before cargo-mires emitted its report.
    const lines = trimmed.split(/\r?\n/);
    for (let i = lines.length - 1; i >= 0; i -= 1) {
      const line = lines[i].trim();
      if (line.startsWith("{") && line.endsWith("}")) {
        try {
          return JSON.parse(line);
        } catch {
          // keep scanning
        }
      }
    }
    const snippet = trimmed.length > 240 ? `${trimmed.slice(0, 240)}...` : trimmed;
    throw new Error(
      `Failed to parse JSON build report from \`cargo mires build --message-format=json\`: ${snippet}`
    );
  }
}

function validateBuildReport(raw) {
  const parsed = typeof raw === "string" ? parseJsonOutput(raw) : raw;
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Invalid cargo-mires build report: expected a JSON object");
  }
  if (typeof parsed.program !== "string" || parsed.program.trim().length === 0) {
    throw new Error('Invalid cargo-mires build report: missing non-empty string field "program"');
  }
  if (parsed.chunks !== undefined) {
    if (!Array.isArray(parsed.chunks)) {
      throw new Error('Invalid cargo-mires build report: field "chunks" must be an array');
    }
    for (const chunk of parsed.chunks) {
      if (
        !chunk ||
        typeof chunk !== "object" ||
        typeof chunk.name !== "string" ||
        chunk.name.length === 0 ||
        typeof chunk.path !== "string" ||
        chunk.path.length === 0
      ) {
        throw new Error(
          'Invalid cargo-mires build report: each chunk must have non-empty string "name" and "path"'
        );
      }
    }
  }
  if (parsed.dep_files !== undefined) {
    if (!Array.isArray(parsed.dep_files) || !parsed.dep_files.every((f) => typeof f === "string")) {
      throw new Error('Invalid cargo-mires build report: field "dep_files" must be a string array');
    }
  }
  if (parsed.external_imports !== undefined) {
    if (
      !Array.isArray(parsed.external_imports) ||
      !parsed.external_imports.every((s) => typeof s === "string")
    ) {
      throw new Error(
        'Invalid cargo-mires build report: field "external_imports" must be a string array'
      );
    }
  }

  return {
    ...parsed,
    source_map: parsed.source_map ?? null,
    dts: parsed.dts ?? null,
    runtime_file: parsed.runtime_file ?? null,
    package_json: parsed.package_json ?? null,
    manifest_path: parsed.manifest_path ?? null,
    manifest: parsed.manifest ?? null,
    chunks: parsed.chunks ?? [],
    external_imports: parsed.external_imports ?? [],
    dep_files: parsed.dep_files ?? [],
  };
}

function buildCargoMiresArgs(options, profile) {
  const crateDir = options.crateDir ? path.resolve(options.crateDir) : process.cwd();
  const args = ["build", "--message-format", "json", "--format", "esm"];

  if (options.manifestPath) {
    args.push("--manifest-path", resolveFrom(crateDir, options.manifestPath));
  }
  if (options.package) {
    args.push("--package", options.package);
  }
  if (options.outDir) {
    args.push("--out-dir", resolveFrom(crateDir, options.outDir));
  }
  if (profile) {
    args.push("--profile", profile);
  }
  if (options.emitDts === false) {
    args.push("--no-dts");
  } else {
    args.push("--dts");
  }
  if (options.sourceMap === false) {
    args.push("--no-source-map");
  } else {
    args.push("--source-map");
  }
  if (options.runtime) {
    args.push("--runtime", options.runtime);
  }
  if (options.shimModule) {
    args.push("--shim-module", options.shimModule);
  }
  if (options.discoverChunks) {
    args.push("--discover-chunks", options.discoverChunks);
  }
  if (options.sharedChunk) {
    args.push("--shared-chunk", options.sharedChunk);
  }
  if (options.targetDir) {
    args.push("--target-dir", resolveFrom(crateDir, options.targetDir));
  }
  if (options.miresRoot) {
    args.push("--mires-root", resolveFrom(crateDir, options.miresRoot));
  }
  if (Array.isArray(options.cfgs)) {
    for (const cfg of options.cfgs) {
      args.push("--cfg", cfg);
    }
  }
  if (Array.isArray(options.extraArgs) && options.extraArgs.length > 0) {
    args.push(...options.extraArgs);
  }

  return args;
}

function spawnCapture(command, args, cwd) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      cwd,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    let stdout = "";
    let stderr = "";

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("error", (err) => {
      reject(err);
    });
    child.on("close", (code, signal) => {
      resolve({ code, signal, stdout, stderr });
    });
  });
}

/**
 * Runs `cargo-mires build --message-format=json` (falling back to `cargo mires` when
 * `cargoMiresBin` is not explicitly configured and `cargo-mires` is absent from PATH)
 * and returns the parsed build report matching `cargo-mires/src/build.rs`.
 */
export async function runCargoMiresBuild(options = {}) {
  const cwd = options.crateDir ? path.resolve(options.crateDir) : process.cwd();
  const profile = options.profile ?? "dev";
  const buildArgs = buildCargoMiresArgs(options, profile);

  let command;
  let fullArgs;
  let allowCargoFallback = false;

  if (options.cargoMiresBin === undefined) {
    command = "cargo-mires";
    fullArgs = buildArgs;
    allowCargoFallback = true;
  } else if (Array.isArray(options.cargoMiresBin)) {
    if (options.cargoMiresBin.length === 0 || typeof options.cargoMiresBin[0] !== "string") {
      throw new Error("vite-plugin-mires: `cargoMiresBin` array must start with a command string");
    }
    command = options.cargoMiresBin[0];
    fullArgs = [...options.cargoMiresBin.slice(1), ...buildArgs];
  } else if (typeof options.cargoMiresBin === "string" && options.cargoMiresBin.trim().length > 0) {
    command = options.cargoMiresBin;
    fullArgs = buildArgs;
  } else {
    throw new Error("vite-plugin-mires: `cargoMiresBin` must be a non-empty string or string array");
  }

  if (typeof options.execBuild === "function") {
    const raw = await options.execBuild({
      command,
      args: fullArgs,
      cwd,
      profile,
      options,
    });
    return validateBuildReport(raw);
  }

  let result;
  let invokedCommand = command;
  let invokedArgs = fullArgs;
  try {
    result = await spawnCapture(command, fullArgs, cwd);
  } catch (err) {
    if (allowCargoFallback && err && err.code === "ENOENT") {
      invokedCommand = "cargo";
      invokedArgs = ["mires", ...buildArgs];
      result = await spawnCapture(invokedCommand, invokedArgs, cwd);
    } else {
      throw new Error(
        `Failed to execute \`${command}\`: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  if (result.code !== 0) {
    const detail = (result.stderr || result.stdout || "").trim();
    const exitDesc = result.signal ? `signal ${result.signal}` : `exit code ${result.code}`;
    throw new Error(
      `\`${invokedCommand} ${invokedArgs.join(" ")}\` failed (${exitDesc})${detail ? `:\n${detail}` : ""}`
    );
  }

  return validateBuildReport(result.stdout);
}

function indexEmittedFiles(report) {
  const emitted = new Map();
  const programPath = path.resolve(report.program);
  emitted.set(programPath, {
    path: programPath,
    sourceMap: report.source_map ? path.resolve(report.source_map) : null,
    kind: "entry",
    isLocalAsset: false,
    refreshEligible: true,
  });

  const chunksByName = new Map();
  for (const chunk of report.chunks) {
    const chunkPath = path.resolve(chunk.path);
    const chunkMap = chunk.source_map ? path.resolve(chunk.source_map) : null;
    chunksByName.set(chunk.name, { ...chunk, path: chunkPath, source_map: chunkMap });
    emitted.set(chunkPath, {
      path: chunkPath,
      sourceMap: chunkMap,
      kind: "chunk",
      isLocalAsset: false,
      refreshEligible: true,
    });
  }

  if (report.runtime_file) {
    const runtimePath = path.resolve(report.runtime_file);
    if (!emitted.has(runtimePath)) {
      emitted.set(runtimePath, {
        path: runtimePath,
        sourceMap: null,
        kind: "runtime",
        isLocalAsset: false,
        refreshEligible: false,
      });
    }
  }

  // Also index extra emitted JS chunks (such as `shared.mjs`) listed in the linker artifact manifest.
  if (
    report.out_dir &&
    report.manifest &&
    typeof report.manifest === "object" &&
    report.manifest.artifacts &&
    typeof report.manifest.artifacts === "object"
  ) {
    const outDir = path.resolve(report.out_dir);
    for (const [relName, artifact] of Object.entries(report.manifest.artifacts)) {
      if (!/\.(?:m?js)$/.test(relName)) {
        continue;
      }
      const absPath = path.resolve(outDir, relName);
      if (!emitted.has(absPath)) {
        const relMap =
          artifact && typeof artifact === "object" && typeof artifact.source_map === "string"
            ? path.resolve(outDir, artifact.source_map)
            : null;
        const isRuntimeArtifact =
          artifact && typeof artifact === "object" && artifact.role === "runtime";
        emitted.set(absPath, {
          path: absPath,
          sourceMap: relMap,
          kind: isRuntimeArtifact ? "runtime" : "chunk",
          isLocalAsset: false,
          refreshEligible: !isRuntimeArtifact,
        });
      }
    }
  }

  return { programPath, emitted, chunksByName };
}

function classifyDepFiles(depFiles) {
  const exactPaths = new Set();
  const dirPaths = new Set();

  for (const dep of depFiles) {
    const resolved = path.resolve(dep);
    exactPaths.add(resolved);
    try {
      if (fs.statSync(resolved).isDirectory()) {
        dirPaths.add(resolved);
      }
    } catch {
      // File or directory may not exist in mocked test environments; exact match still works.
    }
  }

  return { exactPaths, dirPaths };
}

/**
 * Vite plugin that compiles a Rust crate via `cargo mires build --message-format=json`,
 * resolves `virtual:mires` and `virtual:mires/<chunk>` to emitted ESM artifacts, resolves
 * crate-local copied JS assets, composes Rust source maps, leaves external npm imports to Vite,
 * and supports React Fast Refresh HMR and live rebuilds in dev mode.
 */
export function miresPlugin(options = {}) {
  const virtualId = normalizeVirtualId(options.virtualId);
  const virtualChunkPrefix = `${virtualId}/`;
  const pinnedProfile = options.profile;
  const sourceMapEnabled = options.sourceMap !== false;
  const reactRefreshMode = normalizeReactRefreshOption(options.reactRefresh);
  const refreshRuntimeId = normalizeRefreshRuntimeId(options.refreshRuntimeId);
  const debounceMs =
    typeof options.debounceMs === "number" && options.debounceMs >= 0
      ? options.debounceMs
      : DEFAULT_DEBOUNCE_MS;

  let resolvedProfile = pinnedProfile ?? "dev";
  let isServe = false;
  let commandResolved = false;
  let report = null;
  let programPath = null;
  let outDirPath = null;
  let emittedFiles = new Map();
  let chunksByName = new Map();
  let externalImports = new Set();
  let watchedExactPaths = new Set();
  let watchedDirPaths = new Set();
  let addedToWatcher = new Set();

  let devServer = null;
  let debounceTimer = null;
  let activeBuildPromise = null;
  let rebuildPending = false;

  function isReactRefreshActive() {
    if (!isServe || reactRefreshMode === false) {
      return false;
    }
    if (reactRefreshMode === true) {
      return true;
    }
    for (const specifier of externalImports) {
      if (REACT_JSX_RUNTIMES.has(specifier)) {
        return true;
      }
    }
    return false;
  }

  function syncServerWatcher() {
    if (!devServer || !devServer.watcher || typeof devServer.watcher.add !== "function") {
      return;
    }
    const toAdd = [];
    for (const dep of watchedExactPaths) {
      if (!addedToWatcher.has(dep)) {
        addedToWatcher.add(dep);
        toAdd.push(dep);
      }
    }
    if (toAdd.length > 0) {
      devServer.watcher.add(toAdd);
    }
  }

  function applyReport(nextReport) {
    const prevEmitted = new Set(emittedFiles.keys());
    const prevLocalAssets = [];
    for (const [key, entry] of emittedFiles.entries()) {
      if (entry.isLocalAsset) {
        prevLocalAssets.push(key);
      }
    }

    const indexed = indexEmittedFiles(nextReport);
    report = nextReport;
    programPath = indexed.programPath;
    outDirPath = nextReport.out_dir ? path.resolve(nextReport.out_dir) : path.dirname(programPath);
    emittedFiles = indexed.emitted;
    chunksByName = indexed.chunksByName;
    externalImports = new Set(nextReport.external_imports);

    // Carry forward previously resolved crate-local JS assets that still exist inside `outDirPath`
    // so subsequent `load()` calls after HMR invalidation continue serving them cleanly.
    for (const assetPath of prevLocalAssets) {
      if (
        !emittedFiles.has(assetPath) &&
        isPathInsideDir(assetPath, outDirPath) &&
        isExistingFile(assetPath)
      ) {
        emittedFiles.set(assetPath, {
          path: assetPath,
          sourceMap: null,
          kind: "local-asset",
          isLocalAsset: true,
          refreshEligible: false,
        });
      }
    }

    const classified = classifyDepFiles(nextReport.dep_files);
    watchedExactPaths = classified.exactPaths;
    watchedDirPaths = classified.dirPaths;
    syncServerWatcher();

    return prevEmitted;
  }

  async function executeBuild() {
    if (activeBuildPromise) {
      return activeBuildPromise;
    }
    activeBuildPromise = (async () => {
      const nextReport = await runCargoMiresBuild({
        ...options,
        profile: resolvedProfile,
      });
      const prevEmitted = applyReport(nextReport);
      return { report: nextReport, prevEmitted };
    })();

    try {
      return await activeBuildPromise;
    } finally {
      activeBuildPromise = null;
    }
  }

  function clearDebounceTimer() {
    if (debounceTimer !== null) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
  }

  function isTrackedRustInput(filePath) {
    if (!filePath) {
      return false;
    }
    const resolved = path.resolve(filePath);
    if (outDirPath && isPathInsideDir(resolved, outDirPath)) {
      return false;
    }
    if (watchedExactPaths.has(resolved)) {
      return true;
    }
    const base = path.basename(resolved);
    if (resolved.endsWith(".rs") || base === "Cargo.toml" || base === "Cargo.lock") {
      for (const dir of watchedDirPaths) {
        if (isPathInsideDir(resolved, dir)) {
          return true;
        }
      }
    }
    return false;
  }

  function invalidateViteModules(server, ids) {
    const graph = server.moduleGraph;
    const invalidated = new Set();
    if (!graph) {
      return invalidated;
    }
    const invalidateNode = (mod) => {
      if (!mod || invalidated.has(mod)) {
        return;
      }
      invalidated.add(mod);
      if (typeof graph.invalidateModule === "function") {
        graph.invalidateModule(mod);
      }
    };

    for (const id of ids) {
      if (typeof graph.getModuleById === "function") {
        invalidateNode(graph.getModuleById(id));
      }
      if (typeof graph.getModulesByFile === "function") {
        const byFile = graph.getModulesByFile(id);
        if (byFile) {
          for (const mod of byFile) {
            invalidateNode(mod);
          }
        }
      }
    }

    return invalidated;
  }

  function isRefreshEligibleModuleNode(mod) {
    if (!mod || typeof mod !== "object") {
      return false;
    }
    const candidates = [];
    if (typeof mod.file === "string" && mod.file.length > 0) {
      candidates.push(path.resolve(stripQuery(mod.file)));
    }
    if (
      typeof mod.id === "string" &&
      mod.id.length > 0 &&
      mod.id !== virtualId &&
      !mod.id.startsWith(virtualChunkPrefix)
    ) {
      candidates.push(path.resolve(stripQuery(mod.id)));
    }
    for (const candidate of candidates) {
      const entry = emittedFiles.get(candidate);
      if (entry && entry.refreshEligible === true) {
        return true;
      }
    }
    return false;
  }

  function collectHmrUpdates(invalidatedNodes, timestamp) {
    const updates = [];
    const seenPaths = new Set();
    for (const mod of invalidatedNodes) {
      if (!isRefreshEligibleModuleNode(mod)) {
        continue;
      }
      const updatePath = typeof mod.url === "string" && mod.url.length > 0 ? mod.url : mod.id;
      if (typeof updatePath !== "string" || updatePath.length === 0 || seenPaths.has(updatePath)) {
        continue;
      }
      seenPaths.add(updatePath);
      updates.push({
        type: "js-update",
        timestamp,
        path: updatePath,
        acceptedPath: updatePath,
      });
    }
    return updates;
  }

  async function triggerDevRebuild() {
    if (!devServer) {
      return;
    }
    if (activeBuildPromise) {
      rebuildPending = true;
      return;
    }

    do {
      rebuildPending = false;
      try {
        const { prevEmitted } = await executeBuild();
        const idsToInvalidate = new Set([virtualId, ...prevEmitted, ...emittedFiles.keys()]);
        for (const chunkName of chunksByName.keys()) {
          idsToInvalidate.add(`${virtualChunkPrefix}${chunkName}`);
        }
        const invalidatedNodes = invalidateViteModules(devServer, idsToInvalidate);
        if (devServer.ws && typeof devServer.ws.send === "function") {
          const hmrUpdates = isReactRefreshActive()
            ? collectHmrUpdates(invalidatedNodes, Date.now())
            : [];
          if (hmrUpdates.length > 0) {
            devServer.ws.send({
              type: "update",
              updates: hmrUpdates,
            });
          } else {
            devServer.ws.send({ type: "full-reload", path: "*" });
          }
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        const stack = err instanceof Error && err.stack ? err.stack : "";
        if (devServer.config?.logger?.error) {
          devServer.config.logger.error(`[vite-plugin-mires] ${message}`);
        } else {
          console.error(`[vite-plugin-mires] ${message}`);
        }
        if (devServer.ws && typeof devServer.ws.send === "function") {
          devServer.ws.send({
            type: "error",
            err: { message, stack },
          });
        }
      }
    } while (rebuildPending && devServer);
  }

  function scheduleDevRebuild(changedPath) {
    if (!isTrackedRustInput(changedPath)) {
      return;
    }
    clearDebounceTimer();
    debounceTimer = setTimeout(() => {
      debounceTimer = null;
      void triggerDevRebuild();
    }, debounceMs);
  }

  return {
    name: "vite-plugin-mires",

    configResolved(config) {
      commandResolved = true;
      isServe = config.command === "serve";
      if (!pinnedProfile) {
        resolvedProfile = config.command === "build" ? "release-size" : "dev";
      }
    },

    transformIndexHtml(html) {
      if (!isReactRefreshActive()) {
        return html;
      }
      if (typeof html !== "string" || html.includes("$RefreshReg$")) {
        return html;
      }
      const scriptTag = buildReactRefreshPreambleScript(refreshRuntimeId);
      const headOpenMatch = /<head\b[^>]*>/i.exec(html);
      if (headOpenMatch) {
        const insertPos = headOpenMatch.index + headOpenMatch[0].length;
        return `${html.slice(0, insertPos)}\n${scriptTag}${html.slice(insertPos)}`;
      }
      const headCloseMatch = /<\/head>/i.exec(html);
      if (headCloseMatch) {
        const insertPos = headCloseMatch.index;
        return `${html.slice(0, insertPos)}${scriptTag}\n${html.slice(insertPos)}`;
      }
      return `${scriptTag}\n${html}`;
    },

    async buildStart() {
      const { report: built } = await executeBuild();
      if (typeof this?.addWatchFile === "function") {
        for (const dep of built.dep_files) {
          this.addWatchFile(dep);
        }
      }
    },

    async resolveId(source, importer) {
      if (source === virtualId || source.startsWith(virtualChunkPrefix)) {
        if (!report) {
          await executeBuild();
        }
        if (source === virtualId) {
          return programPath;
        }
        const chunkName = source.slice(virtualChunkPrefix.length);
        const chunk = chunksByName.get(chunkName);
        if (!chunk) {
          const available = Array.from(chunksByName.keys());
          const suffix = available.length > 0 ? available.join(", ") : "none";
          throw new Error(
            `vite-plugin-mires: unknown chunk "${chunkName}" requested via "${source}" (available chunks: ${suffix})`
          );
        }
        return chunk.path;
      }

      if (externalImports.has(source)) {
        return null;
      }

      // Resolve relative local chunk/shim/asset imports emitted or copied inside the Mires
      // output directory while leaving external npm specifiers untouched.
      if (importer && (source.startsWith("./") || source.startsWith("../"))) {
        const cleanImporter = path.resolve(stripQuery(importer));
        const importerIsMiresArtifact =
          emittedFiles.has(cleanImporter) ||
          (outDirPath !== null && isPathInsideDir(cleanImporter, outDirPath));
        if (importerIsMiresArtifact) {
          const candidate = path.resolve(path.dirname(cleanImporter), source);
          if (emittedFiles.has(candidate)) {
            return candidate;
          }
          if (outDirPath && isPathInsideDir(candidate, outDirPath) && isExistingFile(candidate)) {
            emittedFiles.set(candidate, {
              path: candidate,
              sourceMap: null,
              kind: "local-asset",
              isLocalAsset: true,
              refreshEligible: false,
            });
            return candidate;
          }
        }
      }

      return null;
    },

    async load(id) {
      const cleanId = path.resolve(stripQuery(id));
      const entry = emittedFiles.get(cleanId);
      if (!entry) {
        return null;
      }

      const rawCode = await fs.promises.readFile(entry.path, "utf8");
      const shouldWrapRefresh = isReactRefreshActive() && entry.refreshEligible === true;

      let code = rawCode;
      let map = null;

      if (!sourceMapEnabled) {
        code = stripSourceMappingUrl(rawCode);
      } else {
        const candidateMapPath = entry.sourceMap ?? `${entry.path}.map`;
        if (fs.existsSync(candidateMapPath)) {
          const rawMap = await fs.promises.readFile(candidateMapPath, "utf8");
          try {
            map = JSON.parse(rawMap);
          } catch (err) {
            throw new Error(
              `vite-plugin-mires: failed to parse source map "${candidateMapPath}": ${
                err instanceof Error ? err.message : String(err)
              }`
            );
          }
          code = stripSourceMappingUrl(rawCode);
        }
      }

      if (shouldWrapRefresh) {
        code = wrapWithReactRefresh(code, entry.path, { refreshRuntimeId });
      }

      return { code, map };
    },

    configureServer(server) {
      if (!commandResolved) {
        isServe = true;
      }
      devServer = server;
      addedToWatcher = new Set();
      syncServerWatcher();

      if (server.watcher && typeof server.watcher.on === "function") {
        server.watcher.on("change", scheduleDevRebuild);
        server.watcher.on("add", scheduleDevRebuild);
        server.watcher.on("unlink", scheduleDevRebuild);
      }

      if (server.httpServer && typeof server.httpServer.once === "function") {
        server.httpServer.once("close", () => {
          clearDebounceTimer();
          devServer = null;
        });
      }
    },

    closeBundle() {
      clearDebounceTimer();
    },
  };
}

export default miresPlugin;
