export const DEFAULT_REFRESH_RUNTIME_ID = "/@react-refresh";
export const REACT_JSX_RUNTIMES = new Set(["react/jsx-runtime", "react/jsx-dev-runtime"]);
const DEV_ESM_PARTS_SPECIFIER_RE = /^\.\/(?:[^/]+\.)?parts\/.+\.(?:m?js)$/;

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

export function normalizeReactRefreshOption(raw, label = "vite-plugin-mires") {
  const mode = raw === undefined ? "auto" : raw;
  if (mode !== "auto" && mode !== true && mode !== false) {
    throw new Error(`${label}: \`reactRefresh\` must be \`"auto"\`, \`true\`, or \`false\``);
  }
  return mode;
}

export function normalizeRefreshRuntimeId(raw, label = "vite-plugin-mires") {
  if (raw === undefined) {
    return DEFAULT_REFRESH_RUNTIME_ID;
  }
  if (typeof raw !== "string" || raw.trim().length === 0) {
    throw new Error(`${label}: \`refreshRuntimeId\` must be a non-empty string`);
  }
  return raw.trim();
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

  const pushToken = (type, value, stringValue = undefined) => {
    const tok = { type, value, hadNewlineBefore: hadNewline };
    if (stringValue !== undefined) {
      tok.stringValue = stringValue;
    }
    tokens.push(tok);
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

    if (ch === " " || ch === "\t" || ch === "\v" || ch === "\f" || ch === "\uFEFF") {
      i += 1;
      continue;
    }
    if (ch === "\n" || ch === "\r" || ch === "\u2028" || ch === "\u2029") {
      hadNewline = true;
      i += 1;
      continue;
    }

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

    if (ch === '"' || ch === "'") {
      const quote = ch;
      i += 1;
      let strVal = "";
      while (i < len) {
        if (code[i] === "\\") {
          if (i + 1 < len) {
            strVal += code[i + 1];
            i += 2;
            continue;
          }
          break;
        }
        if (code[i] === quote) {
          i += 1;
          break;
        }
        if (code[i] === "\n" || code[i] === "\r") {
          break;
        }
        strVal += code[i];
        i += 1;
      }
      pushToken("literal", "string", strVal);
      continue;
    }

    if (ch === "`") {
      i += 1;
      scanTemplateTail();
      continue;
    }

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

    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < len && isIdentPart(code[i])) {
        i += 1;
      }
      pushToken("ident", code.slice(start, i));
      continue;
    }

    if (
      (ch >= "0" && ch <= "9") ||
      (ch === "." && i + 1 < len && code[i + 1] >= "0" && code[i + 1] <= "9")
    ) {
      i += 1;
      while (i < len && (isIdentPart(code[i]) || code[i] === ".")) {
        i += 1;
      }
      pushToken("literal", "number");
      continue;
    }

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

function extractReactComponentExportsFromTokens(tokens) {
  const results = [];
  const seen = new Set();

  // First pass: collect top-level plain (non-extending) class declarations so `class User {}`
  // exported via `export { User }` or `export default User` is not misclassified as a component.
  const plainClassNames = new Set();
  {
    let bDepth = 0;
    let pDepth = 0;
    let kDepth = 0;
    for (let i = 0; i < tokens.length; i += 1) {
      const tok = tokens[i];
      if (tok.type === "punct") {
        if (tok.value === "{") bDepth += 1;
        else if (tok.value === "}") bDepth = Math.max(0, bDepth - 1);
        else if (tok.value === "(") pDepth += 1;
        else if (tok.value === ")") pDepth = Math.max(0, pDepth - 1);
        else if (tok.value === "[") kDepth += 1;
        else if (tok.value === "]") kDepth = Math.max(0, kDepth - 1);
        continue;
      }
      if (bDepth === 0 && pDepth === 0 && kDepth === 0 && tok.type === "ident" && tok.value === "class") {
        const prev = i > 0 ? tokens[i - 1] : null;
        if (prev && prev.type === "punct" && prev.value === ".") {
          continue;
        }
        const nameTok = tokens[i + 1];
        const afterName = tokens[i + 2];
        if (
          nameTok &&
          nameTok.type === "ident" &&
          !(afterName && afterName.type === "ident" && afterName.value === "extends")
        ) {
          plainClassNames.add(nameTok.value);
        }
      }
    }
  }

  const addComponent = (localName, exportName, fromSpecifier = undefined) => {
    if (!isValidIdentifier(localName)) {
      return;
    }
    if (!fromSpecifier && plainClassNames.has(localName)) {
      return;
    }
    const key = `${localName}\0${exportName}\0${fromSpecifier ?? ""}`;
    if (!seen.has(key)) {
      seen.add(key);
      results.push(
        fromSpecifier
          ? { localName, exportName, from: fromSpecifier }
          : { localName, exportName }
      );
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

    // Never register TypeScript ambient declarations (`export declare class/function/const ...`).
    if (t1.type === "ident" && t1.value === "declare") {
      continue;
    }

    if (t1.type === "punct" && t1.value === "{") {
      let closeIdx = i + 2;
      while (closeIdx < tokens.length && !(tokens[closeIdx].type === "punct" && tokens[closeIdx].value === "}")) {
        closeIdx += 1;
      }
      if (closeIdx >= tokens.length) {
        break;
      }
      const afterClose = tokens[closeIdx + 1];
      const isReexport = Boolean(afterClose && afterClose.type === "ident" && afterClose.value === "from");
      const fromTok = isReexport ? tokens[closeIdx + 2] : null;
      const devEsmFrom =
        isReexport &&
        fromTok &&
        fromTok.type === "literal" &&
        fromTok.value === "string" &&
        typeof fromTok.stringValue === "string" &&
        DEV_ESM_PARTS_SPECIFIER_RE.test(fromTok.stringValue)
          ? fromTok.stringValue
          : null;

      if (!isReexport || devEsmFrom) {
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
                addComponent(localName, "default", devEsmFrom ?? undefined);
              }
            } else if (isPascalCaseIdentifier(exportName)) {
              addComponent(localName, exportName, devEsmFrom ?? undefined);
            }
            continue;
          }
          k += 1;
        }
      }
      i = closeIdx;
      continue;
    }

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
      if (declTok && declTok.type === "ident" && declTok.value === "function") {
        const nameTok = tokens[k + 1];
        if (nameTok && nameTok.type === "ident" && isPascalCaseIdentifier(nameTok.value)) {
          addComponent(nameTok.value, nameTok.value);
        }
        continue;
      }
      if (declTok && declTok.type === "ident" && declTok.value === "class") {
        const nameTok = tokens[k + 1];
        const extendsTok = tokens[k + 2];
        if (
          nameTok &&
          nameTok.type === "ident" &&
          isPascalCaseIdentifier(nameTok.value) &&
          extendsTok &&
          extendsTok.type === "ident" &&
          extendsTok.value === "extends"
        ) {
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

    if (t1.type === "ident" && t1.value === "function") {
      const nameTok = tokens[i + 2];
      if (nameTok && nameTok.type === "ident" && isPascalCaseIdentifier(nameTok.value)) {
        addComponent(nameTok.value, nameTok.value);
      }
      continue;
    }

    if (t1.type === "ident" && t1.value === "class") {
      const nameTok = tokens[i + 2];
      const extendsTok = tokens[i + 3];
      if (
        nameTok &&
        nameTok.type === "ident" &&
        isPascalCaseIdentifier(nameTok.value) &&
        extendsTok &&
        extendsTok.type === "ident" &&
        extendsTok.value === "extends"
      ) {
        addComponent(nameTok.value, nameTok.value);
      }
      continue;
    }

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

/**
 * Extracts top-level exported PascalCase React component bindings from emitted ESM code.
 *
 * Plain non-extending ES6 classes (`export class User {}`, `class User {} export { User }`) and
 * TypeScript `export declare ...` forms are excluded because they are never React components.
 * `--dev-esm` partition re-exports (`export { Foo } from "./...parts/..."`) are included with
 * their `from` specifier so Fast Refresh can import and register them cleanly.
 */
export function extractReactComponentExports(code) {
  if (typeof code !== "string" || code.length === 0) {
    return [];
  }
  return extractReactComponentExportsFromTokens(tokenizeJs(code));
}

const MIRES_COMPONENT_FACTORY_RE = /__mires_component(?:\$h[0-9a-f]+)?$/;

function extractMiresComponentFactoriesFromTokens(tokens) {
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
 * Extracts top-level zero-parameter `#[component]` factory functions (`...___mires_component$h...()`)
 * emitted by `mires-react-macro`.
 */
export function extractMiresComponentFactories(code) {
  if (typeof code !== "string" || code.length === 0) {
    return [];
  }
  return extractMiresComponentFactoriesFromTokens(tokenizeJs(code));
}

/**
 * Inspects emitted ESM code for React Fast Refresh targets in a single tokenization pass.
 */
export function inspectReactRefreshTargets(code) {
  if (typeof code !== "string" || code.length === 0) {
    return { components: [], componentFactories: [], hasTargets: false };
  }
  const tokens = tokenizeJs(code);
  const components = extractReactComponentExportsFromTokens(tokens);
  const componentFactories = extractMiresComponentFactoriesFromTokens(tokens);
  const hasTargets =
    components.length > 0 ||
    componentFactories.length > 0 ||
    code.includes("__miresRefreshRegister");
  return { components, componentFactories, hasTargets };
}

const MIRES_HOOK_SIG_RE = /["']__mires_hook_sig:([A-Za-z0-9_$]+):([^"']+)["']/g;

/**
 * Extracts static debug-build React hook signature markers emitted by `#[component(export)]`.
 */
export function extractMiresHookSignatures(code) {
  const sigs = new Map();
  if (typeof code !== "string" || code.length === 0) {
    return sigs;
  }
  MIRES_HOOK_SIG_RE.lastIndex = 0;
  let match;
  while ((match = MIRES_HOOK_SIG_RE.exec(code)) !== null) {
    sigs.set(match[1], match[2]);
  }
  return sigs;
}

/**
 * Appends a React Fast Refresh HMR registration and acceptance footer to an emitted ESM module
 * without shifting original source-map line numbers.
 */
export function wrapWithReactRefresh(code, moduleId, options = {}) {
  const refreshRuntimeId = normalizeRefreshRuntimeId(options.refreshRuntimeId);
  const hasPreExtractedComponents = Array.isArray(options.components);
  const hasPreExtractedFactories = Array.isArray(options.componentFactories);
  let components;
  let componentFactories;
  if (hasPreExtractedComponents && hasPreExtractedFactories) {
    components = options.components;
    componentFactories = options.componentFactories;
  } else if (!hasPreExtractedComponents && !hasPreExtractedFactories) {
    const tokens = typeof code === "string" && code.length > 0 ? tokenizeJs(code) : null;
    components = tokens ? extractReactComponentExportsFromTokens(tokens) : [];
    componentFactories = tokens ? extractMiresComponentFactoriesFromTokens(tokens) : [];
  } else {
    components = hasPreExtractedComponents
      ? options.components
      : extractReactComponentExports(code);
    componentFactories = hasPreExtractedFactories
      ? options.componentFactories
      : extractMiresComponentFactories(code);
  }
  const hookSignatures = extractMiresHookSignatures(code);

  const reexportImports = [];
  const resolvedComponents = [];
  let reexpCounter = 0;

  for (const comp of components) {
    if (!comp || !isValidIdentifier(comp.localName)) {
      continue;
    }
    if (typeof comp.from === "string" && comp.from.length > 0) {
      const binding = `__miresReexp_${reexpCounter}`;
      reexpCounter += 1;
      reexportImports.push(
        `import { ${comp.localName} as ${binding} } from ${JSON.stringify(comp.from)};`
      );
      resolvedComponents.push({
        binding,
        localName: comp.localName,
        exportName: comp.exportName,
      });
    } else {
      resolvedComponents.push({
        binding: comp.localName,
        localName: comp.localName,
        exportName: comp.exportName,
      });
    }
  }

  const lines = [
    `import * as __miresRefreshNs from ${JSON.stringify(refreshRuntimeId)};`,
    ...reexportImports,
    "if (import.meta.hot) {",
    "  const __miresRefreshRuntime = typeof __miresRefreshNs.register === \"function\" || typeof __miresRefreshNs.getRefreshReg === \"function\" ? __miresRefreshNs : __miresRefreshNs.default;",
    "  const __miresDirectReg = typeof __miresRefreshRuntime?.register === \"function\" ? __miresRefreshRuntime.register.bind(__miresRefreshRuntime) : null;",
    `  const __miresScopedReg = !__miresDirectReg && typeof __miresRefreshRuntime?.getRefreshReg === "function" ? __miresRefreshRuntime.getRefreshReg(${JSON.stringify(moduleId)}) : null;`,
    "  const __miresCreateSig = typeof __miresRefreshRuntime?.createSignatureFunctionForTransform === \"function\" ? __miresRefreshRuntime.createSignatureFunctionForTransform.bind(__miresRefreshRuntime) : null;",
    "  const __miresIsReactComponent = (v) => typeof v === \"function\" && (Boolean(v.prototype?.isReactComponent) || !/^\\s*class(?:\\s|\\{)/.test(Function.prototype.toString.call(v)));",
    "  const __miresPrevComps = {};",
    "  let __miresRegisteredAny = false;",
    "  const __miresPrevReg = globalThis.__miresRefreshRegister;",
    "  const __miresPrevSig = globalThis.__miresRefreshSig;",
    "  globalThis.__miresRefreshRegister = (type, id) => {",
    "    __miresRegisteredAny = true;",
    "    if (__miresDirectReg) __miresDirectReg(type, id);",
    "    else if (__miresScopedReg) __miresScopedReg(type, id);",
    "  };",
    "  globalThis.__miresRefreshSig = (type, key, forceReset = false) => {",
    "    if (__miresCreateSig && typeof type === \"function\" && typeof key === \"string\") {",
    "      const __sig = __miresCreateSig();",
    "      __sig(type, key, forceReset);",
    "      __sig();",
    "    }",
    "    return type;",
    "  };",
    "  try {",
  ];

  for (const factoryName of componentFactories) {
    if (!isValidIdentifier(factoryName)) {
      continue;
    }
    lines.push(`    if (typeof ${factoryName} === "function") ${factoryName}();`);
  }

  for (const { binding, localName, exportName } of resolvedComponents) {
    const refreshId = `${moduleId} ${exportName}`;
    const hookSig = hookSignatures.get(exportName) ?? hookSignatures.get(localName);
    lines.push(
      `    if (__miresIsReactComponent(${binding})) {`,
      `      __miresRegisteredAny = true;`,
      `      __miresPrevComps[${JSON.stringify(exportName)}] = ${binding};`,
      `      if (__miresDirectReg) __miresDirectReg(${binding}, ${JSON.stringify(refreshId)});`,
      `      else if (__miresScopedReg) __miresScopedReg(${binding}, ${JSON.stringify(exportName)});`,
      ...(hookSig
        ? [
            `      if (typeof globalThis.__miresRefreshSig === "function") globalThis.__miresRefreshSig(${binding}, ${JSON.stringify(hookSig)});`,
          ]
        : []),
      "    }"
    );
  }

  lines.push(
    "  } finally {",
    "    globalThis.__miresRefreshRegister = __miresPrevReg !== undefined ? __miresPrevReg : (type, id) => {",
    "      if (__miresDirectReg) __miresDirectReg(type, id);",
    "      else if (typeof __miresRefreshRuntime?.getRefreshReg === \"function\") __miresRefreshRuntime.getRefreshReg(\"mires\")(type, id);",
    "    };",
    "    if (__miresPrevSig !== undefined) globalThis.__miresRefreshSig = __miresPrevSig;",
    "  }",
    "  import.meta.hot.accept((__nextExports) => {",
    "    if (!__nextExports) return;",
    "    if (typeof __miresRefreshRuntime?.performReactRefresh === \"function\") {",
    "      __miresRefreshRuntime.performReactRefresh();",
    "    } else if (typeof __miresRefreshRuntime?.validateRefreshBoundaryAndEnqueueUpdate === \"function\") {",
    "      const __keys = Object.keys(__miresPrevComps);",
    "      let __prevBoundary = __miresPrevComps;",
    "      let __nextBoundary = {};",
    "      if (__keys.length > 0) {",
    "        for (const __k of __keys) {",
    "          if (__k in __nextExports) __nextBoundary[__k] = __nextExports[__k];",
    "        }",
    "      } else if (__miresRegisteredAny) {",
    "        const MiresInternalBoundary = function MiresInternalBoundary() {};",
    "        __prevBoundary = { MiresInternalBoundary };",
    "        __nextBoundary = { MiresInternalBoundary };",
    "      }",
    `      const __msg = __miresRefreshRuntime.validateRefreshBoundaryAndEnqueueUpdate(${JSON.stringify(moduleId)}, __prevBoundary, __nextBoundary);`,
    "      if (__msg && typeof import.meta.hot.invalidate === \"function\") import.meta.hot.invalidate(__msg);",
    "    }",
    "  });",
    "}",
    ""
  );

  const prefix = code.length === 0 || code.endsWith("\n") ? code : `${code}\n`;
  return `${prefix}${lines.join("\n")}`;
}

export function buildReactRefreshPreambleScript(refreshRuntimeId) {
  return [
    '<script type="module">',
    `import * as __RefreshNs from ${JSON.stringify(refreshRuntimeId)};`,
    'const RefreshRuntime = typeof __RefreshNs.injectIntoGlobalHook === "function" ? __RefreshNs : __RefreshNs.default;',
    "RefreshRuntime.injectIntoGlobalHook(window);",
    "window.$RefreshReg$ = () => {};",
    'window.$RefreshSig$ = typeof RefreshRuntime.createSignatureFunctionForTransform === "function" ? RefreshRuntime.createSignatureFunctionForTransform : () => (type) => type;',
    "window.__vite_plugin_react_preamble_installed__ = true;",
    "window.__miresRefreshRegister = (type, id) => {",
    '  if (typeof RefreshRuntime.register === "function") RefreshRuntime.register(type, id);',
    '  else if (typeof RefreshRuntime.getRefreshReg === "function") RefreshRuntime.getRefreshReg("mires")(type, id);',
    "};",
    "window.__miresRefreshSig = (type, key, forceReset = false) => {",
    '  if (typeof RefreshRuntime.createSignatureFunctionForTransform === "function" && typeof type === "function" && typeof key === "string") {',
    "    const __sig = RefreshRuntime.createSignatureFunctionForTransform();",
    "    __sig(type, key, forceReset);",
    "    __sig();",
    "  }",
    "  return type;",
    "};",
    "</script>",
  ].join("\n");
}
