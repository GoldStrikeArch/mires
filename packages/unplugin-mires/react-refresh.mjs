import crypto from "node:crypto";
import path from "node:path";

export const DEFAULT_REFRESH_RUNTIME_ID = "/@react-refresh";
export const REACT_JSX_RUNTIMES = new Set(["react/jsx-runtime", "react/jsx-dev-runtime"]);
const DEV_ESM_PARTS_SPECIFIER_RE = /^\.\/(?:[^/]+\.)?parts\/.+\.(?:m?js)$/;

export function isDevEsmPartsSpecifier(specifier) {
  return typeof specifier === "string" && DEV_ESM_PARTS_SPECIFIER_RE.test(specifier);
}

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
const UNARY_PREFIX_CONTINUATION_KEYWORDS = new Set([
  "typeof",
  "void",
  "delete",
  "await",
  "new",
]);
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

export function tokenizeJs(code) {
  const tokens = [];
  const templateBraceStack = [];
  const len = code.length;
  let i = 0;
  let braceDepth = 0;
  let hadNewline = false;

  const pushToken = (type, value, start, end, stringValue = undefined) => {
    const tok = { type, value, start, end, hadNewlineBefore: hadNewline };
    if (stringValue !== undefined) {
      tok.stringValue = stringValue;
    }
    tokens.push(tok);
    hadNewline = false;
  };

  const scanTemplateTail = (segStart) => {
    while (i < len) {
      const ch = code[i];
      if (ch === "\\") {
        i += 2;
        continue;
      }
      if (ch === "`") {
        i += 1;
        pushToken("literal", "template", segStart, i);
        return;
      }
      if (ch === "$" && i + 1 < len && code[i + 1] === "{") {
        const braceStart = i + 1;
        i += 2;
        pushToken("literal", "template-head", segStart, braceStart);
        templateBraceStack.push(braceDepth);
        braceDepth += 1;
        pushToken("punct", "{", braceStart, i);
        return;
      }
      if (ch === "\n" || ch === "\r") {
        hadNewline = true;
      }
      i += 1;
    }
    pushToken("literal", "template", segStart, i);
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
      const start = i;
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
      pushToken("literal", "string", start, i, strVal);
      continue;
    }

    if (ch === "`") {
      const start = i;
      i += 1;
      scanTemplateTail(start);
      continue;
    }

    if (ch === "/") {
      const prev = tokens.length > 0 ? tokens[tokens.length - 1] : null;
      if (canStartRegex(prev)) {
        const start = i;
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
          pushToken("literal", "regex", start, i);
          continue;
        }
      }
      const start = i;
      i += 1;
      pushToken("punct", "/", start, i);
      continue;
    }

    if (isIdentStart(ch)) {
      const start = i;
      i += 1;
      while (i < len && isIdentPart(code[i])) {
        i += 1;
      }
      pushToken("ident", code.slice(start, i), start, i);
      continue;
    }

    if (
      (ch >= "0" && ch <= "9") ||
      (ch === "." && i + 1 < len && code[i + 1] >= "0" && code[i + 1] <= "9")
    ) {
      const start = i;
      i += 1;
      while (i < len && (isIdentPart(code[i]) || code[i] === ".")) {
        i += 1;
      }
      pushToken("literal", "number", start, i);
      continue;
    }

    if (ch === "{") {
      const start = i;
      braceDepth += 1;
      i += 1;
      pushToken("punct", "{", start, i);
      continue;
    }
    if (ch === "}") {
      const start = i;
      braceDepth = Math.max(0, braceDepth - 1);
      i += 1;
      pushToken("punct", "}", start, i);
      if (
        templateBraceStack.length > 0 &&
        templateBraceStack[templateBraceStack.length - 1] === braceDepth
      ) {
        templateBraceStack.pop();
        scanTemplateTail(i);
      }
      continue;
    }

    if ((ch === "+" || ch === "-") && i + 1 < len && code[i + 1] === ch) {
      const start = i;
      i += 2;
      pushToken("punct", ch + ch, start, i);
      continue;
    }

    const start = i;
    i += 1;
    pushToken("punct", ch, start, i);
  }

  return tokens;
}

/**
 * Extracts all top-level runtime exports from emitted ESM code, partitioned into PascalCase React
 * component candidates and non-component exports (such as `loader`, `clientLoader`, `action`,
 * plain helper functions, constants, and plain non-extending classes).
 *
 * TypeScript `export declare ...` forms are excluded because they emit no runtime bindings.
 * `--dev-esm` partition re-exports (`export { Foo } from "./...parts/..."`) retain their `from`
 * specifier so Fast Refresh and Vite HMR can track component vs non-component partitions cleanly.
 */
export function extractModuleExports(code, preTokens = null) {
  if (typeof code !== "string" || code.length === 0) {
    return {
      components: [],
      nonComponentExports: [],
      hasOpaqueNonComponentExports: false,
      hasNonComponentExports: false,
    };
  }

  const tokens = Array.isArray(preTokens) ? preTokens : tokenizeJs(code);
  const components = [];
  const nonComponentExports = [];
  const seenComponents = new Set();
  const seenNonComponents = new Set();
  let hasOpaqueNonComponentExports = false;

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
      addNonComponent(localName, exportName, fromSpecifier);
      return;
    }
    const key = `${localName}\0${exportName}\0${fromSpecifier ?? ""}`;
    if (!seenComponents.has(key)) {
      seenComponents.add(key);
      components.push(
        fromSpecifier
          ? { localName, exportName, from: fromSpecifier }
          : { localName, exportName }
      );
    }
  };

  const addNonComponent = (localName, exportName, fromSpecifier = undefined) => {
    if (!isValidIdentifier(localName)) {
      hasOpaqueNonComponentExports = true;
      return;
    }
    const key = `${localName}\0${exportName}\0${fromSpecifier ?? ""}`;
    if (!seenNonComponents.has(key)) {
      seenNonComponents.add(key);
      nonComponentExports.push(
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

    // `export * from "..."` or `export * as ns from "..."`
    if (t1.type === "punct" && t1.value === "*") {
      hasOpaqueNonComponentExports = true;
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
              } else {
                addNonComponent(localName, "default", devEsmFrom ?? undefined);
              }
            } else if (isPascalCaseIdentifier(exportName)) {
              addComponent(localName, exportName, devEsmFrom ?? undefined);
            } else {
              addNonComponent(localName, exportName, devEsmFrom ?? undefined);
            }
            continue;
          }
          k += 1;
        }
      } else {
        // Non-`.parts/` re-export (`export { Foo } from "./other.mjs"`).
        hasOpaqueNonComponentExports = true;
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
        if (nameTok && nameTok.type === "ident") {
          if (isPascalCaseIdentifier(nameTok.value)) {
            addComponent(nameTok.value, nameTok.value);
          } else {
            addNonComponent(nameTok.value, "default");
          }
        } else {
          hasOpaqueNonComponentExports = true;
        }
        continue;
      }
      if (declTok && declTok.type === "ident" && declTok.value === "class") {
        const nameTok = tokens[k + 1];
        const extendsTok = tokens[k + 2];
        if (nameTok && nameTok.type === "ident") {
          if (
            isPascalCaseIdentifier(nameTok.value) &&
            extendsTok &&
            extendsTok.type === "ident" &&
            extendsTok.value === "extends"
          ) {
            addComponent(nameTok.value, nameTok.value);
          } else {
            addNonComponent(nameTok.value, "default");
          }
        } else {
          hasOpaqueNonComponentExports = true;
        }
        continue;
      }
      const identTok = tokens[i + 2];
      const afterIdent = tokens[i + 3];
      if (
        identTok &&
        identTok.type === "ident" &&
        (!afterIdent ||
          (afterIdent.type === "punct" && afterIdent.value === ";") ||
          afterIdent.hadNewlineBefore)
      ) {
        if (isPascalCaseIdentifier(identTok.value)) {
          addComponent(identTok.value, "default");
        } else {
          addNonComponent(identTok.value, "default");
        }
      } else {
        hasOpaqueNonComponentExports = true;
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
        nameTok.type === "ident"
      ) {
        if (isPascalCaseIdentifier(nameTok.value)) {
          addComponent(nameTok.value, nameTok.value);
        } else {
          addNonComponent(nameTok.value, nameTok.value);
        }
      }
      continue;
    }

    if (t1.type === "ident" && t1.value === "function") {
      const nameTok = tokens[i + 2];
      if (nameTok && nameTok.type === "ident") {
        if (isPascalCaseIdentifier(nameTok.value)) {
          addComponent(nameTok.value, nameTok.value);
        } else {
          addNonComponent(nameTok.value, nameTok.value);
        }
      }
      continue;
    }

    if (t1.type === "ident" && t1.value === "class") {
      const nameTok = tokens[i + 2];
      const extendsTok = tokens[i + 3];
      if (nameTok && nameTok.type === "ident") {
        if (
          isPascalCaseIdentifier(nameTok.value) &&
          extendsTok &&
          extendsTok.type === "ident" &&
          extendsTok.value === "extends"
        ) {
          addComponent(nameTok.value, nameTok.value);
        } else {
          addNonComponent(nameTok.value, nameTok.value);
        }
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
          if (
            !expectingBinding &&
            t.hadNewlineBefore &&
            !isAsiContinuationAcrossNewline(tokens[j - 1], t)
          ) {
            break;
          }
          if (expectingBinding) {
            if (t.type === "ident") {
              if (isPascalCaseIdentifier(t.value)) {
                addComponent(t.value, t.value);
              } else {
                addNonComponent(t.value, t.value);
              }
              expectingBinding = false;
              j += 1;
              continue;
            }
            if (t.type === "punct" && (t.value === "{" || t.value === "[")) {
              hasOpaqueNonComponentExports = true;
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

  return {
    components,
    nonComponentExports,
    hasOpaqueNonComponentExports,
    hasNonComponentExports: nonComponentExports.length > 0 || hasOpaqueNonComponentExports,
  };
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
  return extractModuleExports(code).components;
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
export function extractMiresComponentFactories(code, preTokens = null) {
  if (Array.isArray(preTokens)) {
    return extractMiresComponentFactoriesFromTokens(preTokens);
  }
  if (typeof code !== "string" || code.length === 0) {
    return [];
  }
  return extractMiresComponentFactoriesFromTokens(tokenizeJs(code));
}

/**
 * Inspects emitted ESM code for React Fast Refresh targets, non-component exports, and
 * non-component fingerprints in a single tokenization pass.
 */
export function inspectReactRefreshTargets(code, filePath = null) {
  if (typeof code !== "string" || code.length === 0) {
    return {
      components: [],
      nonComponentExports: [],
      hasOpaqueNonComponentExports: false,
      hasNonComponentExports: false,
      nonComponentParts: new Set(),
      hasLocalNonComponentExports: false,
      nonComponentFingerprints: Object.create(null),
      componentFactories: [],
      hasTargets: false,
    };
  }
  const tokens = tokenizeJs(code);
  const {
    components,
    nonComponentExports,
    hasOpaqueNonComponentExports,
    hasNonComponentExports,
  } = extractModuleExports(code, tokens);
  const componentFactories = extractMiresComponentFactoriesFromTokens(tokens);
  const hasTargets =
    components.length > 0 ||
    componentFactories.length > 0 ||
    code.includes("__miresRefreshRegister");
  const nonComponentParts = new Set();
  let hasLocalNonComponentExports = hasOpaqueNonComponentExports;
  const baseDir = filePath ? path.dirname(path.resolve(filePath)) : null;
  for (const exp of nonComponentExports) {
    if (typeof exp.from === "string" && isDevEsmPartsSpecifier(exp.from)) {
      if (baseDir) {
        nonComponentParts.add(path.resolve(baseDir, exp.from));
      }
    } else {
      hasLocalNonComponentExports = true;
    }
  }
  const nonComponentFingerprints = computeNonComponentExportFingerprints(
    code,
    {
      components,
      nonComponentExports,
      hasOpaqueNonComponentExports,
    },
    tokens,
    componentFactories
  );
  return {
    components,
    nonComponentExports,
    hasOpaqueNonComponentExports,
    hasNonComponentExports,
    nonComponentParts,
    hasLocalNonComponentExports,
    nonComponentFingerprints,
    componentFactories,
    hasTargets,
  };
}

const MIRES_HOOK_SIG_RE = /["']__mires_hook_sig:([A-Za-z0-9_$]+):([^"']+)["']/g;

/**
 * Extracts static debug-build React hook signature markers emitted by `#[component(export)]`.
 */
export function extractMiresHookSignatures(code) {
  const sigs = new Map();
  if (typeof code !== "string" || code.length === 0 || !code.includes("__mires_hook_sig:")) {
    return sigs;
  }
  MIRES_HOOK_SIG_RE.lastIndex = 0;
  let match;
  while ((match = MIRES_HOOK_SIG_RE.exec(code)) !== null) {
    sigs.set(match[1], match[2]);
  }
  return sigs;
}

function skipBalancedBlock(tokens, openIdx, openChar, closeChar) {
  let depth = 0;
  for (let i = openIdx; i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok.type === "punct") {
      if (tok.value === openChar) depth += 1;
      else if (tok.value === closeChar) {
        depth -= 1;
        if (depth === 0) {
          return i;
        }
      }
    }
  }
  return tokens.length - 1;
}

function scanTokenRange(tokens, startIdx, endIdx) {
  const idents = new Set();
  let hasRefreshMarker = false;
  for (let i = startIdx; i <= endIdx && i < tokens.length; i += 1) {
    const tok = tokens[i];
    if (tok.type === "ident") {
      if (tok.value === "__miresRefreshRegister") {
        hasRefreshMarker = true;
      }
      const prev = i > startIdx ? tokens[i - 1] : null;
      if (prev && prev.type === "punct" && prev.value === ".") {
        continue;
      }
      idents.add(tok.value);
    } else if (
      tok.type === "literal" &&
      tok.value === "string" &&
      typeof tok.stringValue === "string" &&
      tok.stringValue.includes("__mires_hook_sig:")
    ) {
      hasRefreshMarker = true;
    }
  }
  return { idents, hasRefreshMarker };
}

const COMPOUND_ASSIGN_SINGLE = new Set(["+", "-", "*", "/", "%", "&", "|", "^"]);
function isAsiContinuationAcrossNewline(prev, next) {
  const prevContinues =
    Boolean(prev) &&
    ((prev.type === "punct" && CONTINUATION_PREV_PUNCT.has(prev.value)) ||
      (prev.type === "ident" &&
        (CONTINUATION_INFIX_KEYWORDS.has(prev.value) ||
          UNARY_PREFIX_CONTINUATION_KEYWORDS.has(prev.value))));
  const nextContinues =
    (next.type === "punct" && CONTINUATION_NEXT_PUNCT.has(next.value)) ||
    (next.type === "ident" && CONTINUATION_INFIX_KEYWORDS.has(next.value));
  return prevContinues || nextContinues;
}

const COMPOUND_ASSIGN_DOUBLE = new Set(["*", "&", "|", "?", "<", ">"]);
const OBJECT_MUTATOR_METHODS = new Set([
  "assign",
  "defineProperty",
  "defineProperties",
  "setPrototypeOf",
]);

function assignmentOperatorLength(tokens, idx, endIdx) {
  if (idx > endIdx) {
    return 0;
  }
  const t0 = tokens[idx];
  if (t0.type !== "punct") {
    return 0;
  }
  if (t0.value === "=") {
    const prev = idx > 0 ? tokens[idx - 1] : null;
    if (
      prev &&
      prev.type === "punct" &&
      prev.end === t0.start &&
      (prev.value === "=" || prev.value === "!" || prev.value === "<" || prev.value === ">")
    ) {
      return 0;
    }
    const t1 = idx + 1 <= endIdx ? tokens[idx + 1] : null;
    if (
      t1 &&
      t1.type === "punct" &&
      t1.start === t0.end &&
      (t1.value === "=" || t1.value === ">")
    ) {
      return 0;
    }
    return 1;
  }
  if (COMPOUND_ASSIGN_SINGLE.has(t0.value)) {
    const t1 = idx + 1 <= endIdx ? tokens[idx + 1] : null;
    if (t1 && t1.type === "punct" && t1.value === "=" && t1.start === t0.end) {
      const t2 = idx + 2 <= endIdx ? tokens[idx + 2] : null;
      if (!(t2 && t2.type === "punct" && t2.value === "=" && t2.start === t1.end)) {
        return 2;
      }
    }
  }
  if (COMPOUND_ASSIGN_DOUBLE.has(t0.value) && idx + 2 <= endIdx) {
    const t1 = tokens[idx + 1];
    const t2 = tokens[idx + 2];
    if (
      t1.type === "punct" &&
      t1.value === t0.value &&
      t1.start === t0.end &&
      t2.type === "punct" &&
      t2.value === "=" &&
      t2.start === t1.end
    ) {
      return 3;
    }
    if (t0.value === ">" && idx + 3 <= endIdx) {
      const t3 = tokens[idx + 3];
      if (
        t1.type === "punct" &&
        t1.value === ">" &&
        t1.start === t0.end &&
        t2.type === "punct" &&
        t2.value === ">" &&
        t2.start === t1.end &&
        t3.type === "punct" &&
        t3.value === "=" &&
        t3.start === t2.end
      ) {
        return 4;
      }
    }
  }
  return 0;
}

function findTopLevelStatementEnd(tokens, startIdx) {
  if (startIdx >= tokens.length) {
    return tokens.length - 1;
  }
  const first = tokens[startIdx];
  if (first.type === "punct" && first.value === "{") {
    return skipBalancedBlock(tokens, startIdx, "{", "}");
  }
  if (first.type === "ident") {
    if (
      first.value === "if" ||
      first.value === "while" ||
      first.value === "for" ||
      first.value === "switch" ||
      first.value === "with"
    ) {
      let scan = startIdx + 1;
      if (first.value === "for" && tokens[scan]?.type === "ident" && tokens[scan].value === "await") {
        scan += 1;
      }
      if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === "(") {
        scan = skipBalancedBlock(tokens, scan, "(", ")") + 1;
      }
      if (scan >= tokens.length) {
        return tokens.length - 1;
      }
      let endIdx =
        tokens[scan].type === "punct" && tokens[scan].value === "{"
          ? skipBalancedBlock(tokens, scan, "{", "}")
          : findTopLevelStatementEnd(tokens, scan);
      if (
        first.value === "if" &&
        endIdx + 1 < tokens.length &&
        tokens[endIdx + 1].type === "ident" &&
        tokens[endIdx + 1].value === "else"
      ) {
        const afterElse = endIdx + 2;
        if (afterElse < tokens.length) {
          endIdx =
            tokens[afterElse].type === "punct" && tokens[afterElse].value === "{"
              ? skipBalancedBlock(tokens, afterElse, "{", "}")
              : findTopLevelStatementEnd(tokens, afterElse);
        }
      }
      return endIdx;
    }
    if (first.value === "try") {
      let endIdx =
        startIdx + 1 < tokens.length &&
        tokens[startIdx + 1].type === "punct" &&
        tokens[startIdx + 1].value === "{"
          ? skipBalancedBlock(tokens, startIdx + 1, "{", "}")
          : startIdx;
      if (
        endIdx + 1 < tokens.length &&
        tokens[endIdx + 1].type === "ident" &&
        tokens[endIdx + 1].value === "catch"
      ) {
        let scan = endIdx + 2;
        if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === "(") {
          scan = skipBalancedBlock(tokens, scan, "(", ")") + 1;
        }
        if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === "{") {
          endIdx = skipBalancedBlock(tokens, scan, "{", "}");
        }
      }
      if (
        endIdx + 1 < tokens.length &&
        tokens[endIdx + 1].type === "ident" &&
        tokens[endIdx + 1].value === "finally"
      ) {
        const scan = endIdx + 2;
        if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === "{") {
          endIdx = skipBalancedBlock(tokens, scan, "{", "}");
        }
      }
      return endIdx;
    }
    if (first.value === "do" && startIdx + 1 < tokens.length) {
      let endIdx =
        tokens[startIdx + 1].type === "punct" && tokens[startIdx + 1].value === "{"
          ? skipBalancedBlock(tokens, startIdx + 1, "{", "}")
          : findTopLevelStatementEnd(tokens, startIdx + 1);
      if (
        endIdx + 1 < tokens.length &&
        tokens[endIdx + 1].type === "ident" &&
        tokens[endIdx + 1].value === "while" &&
        endIdx + 2 < tokens.length &&
        tokens[endIdx + 2].type === "punct" &&
        tokens[endIdx + 2].value === "("
      ) {
        endIdx = skipBalancedBlock(tokens, endIdx + 2, "(", ")");
        if (
          endIdx + 1 < tokens.length &&
          tokens[endIdx + 1].type === "punct" &&
          tokens[endIdx + 1].value === ";"
        ) {
          endIdx += 1;
        }
      }
      return endIdx;
    }
  }

  let scan = startIdx;
  let bd = 0;
  let pd = 0;
  let kd = 0;
  while (scan < tokens.length) {
    const t = tokens[scan];
    if (bd === 0 && pd === 0 && kd === 0) {
      if (t.type === "punct" && t.value === ";") {
        return scan;
      }
      if (
        scan > startIdx &&
        t.hadNewlineBefore &&
        !isAsiContinuationAcrossNewline(tokens[scan - 1], t)
      ) {
        return scan - 1;
      }
    }
    if (t.type === "punct") {
      if (t.value === "{") bd += 1;
      else if (t.value === "}") bd = Math.max(0, bd - 1);
      else if (t.value === "(") pd += 1;
      else if (t.value === ")") pd = Math.max(0, pd - 1);
      else if (t.value === "[") kd += 1;
      else if (t.value === "]") kd = Math.max(0, kd - 1);
    }
    scan += 1;
  }
  return tokens.length - 1;
}

function isPurePropertyReadChain(tokens, startIdx, endIdx) {
  if (startIdx > endIdx || tokens[startIdx].type !== "ident") {
    return false;
  }
  let k = startIdx + 1;
  while (k <= endIdx) {
    if (
      tokens[k].type === "punct" &&
      tokens[k].value === "." &&
      k + 1 <= endIdx &&
      tokens[k + 1].type === "ident"
    ) {
      k += 2;
      continue;
    }
    return false;
  }
  return true;
}

function isHarmlessTopLevelExpr(tokens, startIdx, endIdx) {
  if (startIdx > endIdx) {
    return true;
  }
  if (startIdx === endIdx) {
    return tokens[startIdx].type === "literal" || tokens[startIdx].type === "ident";
  }
  if (tokens[startIdx].type === "ident" && tokens[startIdx].value === "void") {
    const restStart = startIdx + 1;
    if (restStart === endIdx && tokens[restStart].type === "literal") {
      return true;
    }
    return isPurePropertyReadChain(tokens, restStart, endIdx);
  }
  return isPurePropertyReadChain(tokens, startIdx, endIdx);
}

function walkMemberChain(tokens, startIdx, endIdx) {
  if (startIdx > endIdx || tokens[startIdx].type !== "ident") {
    return -1;
  }
  let k = startIdx + 1;
  while (k <= endIdx) {
    if (
      tokens[k].type === "punct" &&
      tokens[k].value === "." &&
      k + 1 <= endIdx &&
      tokens[k + 1].type === "ident"
    ) {
      k += 2;
      continue;
    }
    if (tokens[k].type === "punct" && tokens[k].value === "[") {
      const closeBracket = skipBalancedBlock(tokens, k, "[", "]");
      if (closeBracket > endIdx) {
        return -1;
      }
      k = closeBracket + 1;
      continue;
    }
    break;
  }
  return k;
}

function hasDepthZeroCommaOrAssign(tokens, startIdx, endIdx) {
  let bd = 0;
  let pd = 0;
  let kd = 0;
  for (let i = startIdx; i <= endIdx && i < tokens.length; i += 1) {
    const t = tokens[i];
    if (bd === 0 && pd === 0 && kd === 0) {
      if (t.type === "punct" && t.value === ",") {
        return true;
      }
      if (assignmentOperatorLength(tokens, i, endIdx) > 0) {
        return true;
      }
    }
    if (t.type === "punct") {
      if (t.value === "{") bd += 1;
      else if (t.value === "}") bd = Math.max(0, bd - 1);
      else if (t.value === "(") pd += 1;
      else if (t.value === ")") pd = Math.max(0, pd - 1);
      else if (t.value === "[") kd += 1;
      else if (t.value === "]") kd = Math.max(0, kd - 1);
    }
  }
  return false;
}

function extractMutationTargetIdent(tokens, startIdx, endIdx) {
  if (startIdx > endIdx) {
    return null;
  }
  const first = tokens[startIdx];

  // Prefix `++ident...` / `--ident...`
  if (
    first.type === "punct" &&
    (first.value === "++" || first.value === "--") &&
    startIdx + 1 <= endIdx &&
    tokens[startIdx + 1].type === "ident"
  ) {
    const afterChain = walkMemberChain(tokens, startIdx + 1, endIdx);
    if (afterChain === endIdx + 1) {
      return tokens[startIdx + 1].value;
    }
    return null;
  }

  // `Object.assign(ident..., ...)` / `Object.defineProperty(ident..., ...)` emitted by two-phase cyclic static initializers.
  if (
    first.type === "ident" &&
    first.value === "Object" &&
    startIdx + 4 <= endIdx &&
    tokens[startIdx + 1].type === "punct" &&
    tokens[startIdx + 1].value === "." &&
    tokens[startIdx + 2].type === "ident" &&
    OBJECT_MUTATOR_METHODS.has(tokens[startIdx + 2].value) &&
    tokens[startIdx + 3].type === "punct" &&
    tokens[startIdx + 3].value === "("
  ) {
    const closeParen = skipBalancedBlock(tokens, startIdx + 3, "(", ")");
    if (closeParen === endIdx && startIdx + 4 < closeParen && tokens[startIdx + 4].type === "ident") {
      const afterTarget = walkMemberChain(tokens, startIdx + 4, closeParen - 1);
      if (
        afterTarget > 0 &&
        afterTarget < closeParen &&
        tokens[afterTarget].type === "punct" &&
        tokens[afterTarget].value === ","
      ) {
        return tokens[startIdx + 4].value;
      }
    }
  }

  if (first.type !== "ident") {
    return null;
  }

  const afterChain = walkMemberChain(tokens, startIdx, endIdx);
  if (afterChain <= 0 || afterChain > endIdx) {
    return null;
  }

  // Postfix `ident...++` / `ident...--`
  if (
    afterChain === endIdx &&
    tokens[afterChain].type === "punct" &&
    (tokens[afterChain].value === "++" || tokens[afterChain].value === "--")
  ) {
    return first.value;
  }

  // Direct / member / index assignment `ident(.prop|[...])* <assignOp> <rhs>`
  const opLen = assignmentOperatorLength(tokens, afterChain, endIdx);
  if (opLen > 0) {
    const rhsStart = afterChain + opLen;
    if (rhsStart <= endIdx && !hasDepthZeroCommaOrAssign(tokens, rhsStart, endIdx)) {
      return first.value;
    }
  }

  return null;
}

function readLocationPropKey(tok) {
  if (!tok) {
    return null;
  }
  if (tok.type === "ident") {
    return tok.value;
  }
  if (tok.type === "literal" && tok.value === "string") {
    return tok.stringValue ?? null;
  }
  return null;
}

function isNonNegIntegerToken(tok, code) {
  return (
    Boolean(tok) &&
    tok.type === "literal" &&
    tok.value === "number" &&
    /^\d+$/.test(code.slice(tok.start, tok.end))
  );
}

const HOISTED_FILENAME_IDENT_RE = /^\$(?:fn|fs|hc)[$_]/;
const HOISTED_LOCATION_BINDING_RE = /^(?:\$hc_|loc\$|\$loc)/;

function isCompilerLocationFileExpr(tokens, fromIdx, toIdx) {
  if (fromIdx > toIdx) {
    return false;
  }
  const first = tokens[fromIdx];
  if (fromIdx === toIdx) {
    // Reject bare string literals (`{ filename: "foo.rs", line: 10, col: 4 }`) because real
    // Rust `core::panic::Location` objects lower `filename` through hoisted `$fn_`/`$fs_`/`$hc_`
    // bindings, `__rt.bstr_bytes(...)`, fat-slice `{ $b, $o, $l }`, or `new Uint8Array(...)`.
    return first.type === "ident" && HOISTED_FILENAME_IDENT_RE.test(first.value);
  }
  // `new Uint8Array(...)`
  if (
    fromIdx + 3 <= toIdx &&
    first.type === "ident" &&
    first.value === "new" &&
    tokens[fromIdx + 1]?.type === "ident" &&
    tokens[fromIdx + 1].value === "Uint8Array" &&
    tokens[fromIdx + 2]?.type === "punct" &&
    tokens[fromIdx + 2].value === "(" &&
    tokens[toIdx].type === "punct" &&
    tokens[toIdx].value === ")" &&
    skipBalancedBlock(tokens, fromIdx + 2, "(", ")") === toIdx
  ) {
    return true;
  }
  // `__rt.bstr_bytes(...)`, `__rt.bstr_bytes_const(...)`, `__rt.bstr_of(...)`, or `bstr_*(...)`
  if (tokens[toIdx].type === "punct" && tokens[toIdx].value === ")") {
    if (
      first.type === "ident" &&
      first.value.startsWith("bstr_") &&
      tokens[fromIdx + 1]?.type === "punct" &&
      tokens[fromIdx + 1].value === "(" &&
      skipBalancedBlock(tokens, fromIdx + 1, "(", ")") === toIdx
    ) {
      return true;
    }
    if (
      fromIdx + 3 <= toIdx &&
      first.type === "ident" &&
      tokens[fromIdx + 1]?.type === "punct" &&
      tokens[fromIdx + 1].value === "." &&
      tokens[fromIdx + 2]?.type === "ident" &&
      tokens[fromIdx + 2].value.startsWith("bstr_") &&
      tokens[fromIdx + 3]?.type === "punct" &&
      tokens[fromIdx + 3].value === "(" &&
      skipBalancedBlock(tokens, fromIdx + 3, "(", ")") === toIdx
    ) {
      return true;
    }
  }
  // Inline fat-slice string literal `{ $b: ..., $o: ..., $l: ... }`
  if (
    first.type === "punct" &&
    first.value === "{" &&
    tokens[toIdx].type === "punct" &&
    tokens[toIdx].value === "}" &&
    skipBalancedBlock(tokens, fromIdx, "{", "}") === toIdx
  ) {
    let hasB = false;
    let hasO = false;
    let hasL = false;
    let depth = 0;
    for (let idx = fromIdx + 1; idx < toIdx; idx += 1) {
      const t = tokens[idx];
      if (t.type === "punct") {
        if (t.value === "{" || t.value === "(" || t.value === "[") depth += 1;
        else if (t.value === "}" || t.value === ")" || t.value === "]") depth = Math.max(0, depth - 1);
      } else if (depth === 0 && t.type === "ident" && tokens[idx + 1]?.type === "punct" && tokens[idx + 1].value === ":") {
        if (t.value === "$b") hasB = true;
        else if (t.value === "$o") hasO = true;
        else if (t.value === "$l") hasL = true;
      }
    }
    return hasB && hasO && hasL;
  }
  return false;
}

/**
 * Matches a compiler-emitted Rust `core::panic::Location` object literal at `openBraceIdx`,
 * e.g. `{ filename: __rt.bstr_bytes("src/lib.rs"), line: 12, col: 5 }` or
 * `{ filename: $fn_h01, line: 12, col: 5 }`.
 *
 * Strictly requires `filename` with a compiler byte-string/fat-slice/hoisted expression (never
 * `file` or bare string literals) so user objects like `{ filename: "foo.rs", line: 10, col: 4 }`
 * or `{ file, line, col }` are never falsely normalized.
 */
function matchCallerLocationObject(tokens, openBraceIdx, code) {
  const openTok = tokens[openBraceIdx];
  if (!openTok || openTok.type !== "punct" || openTok.value !== "{") {
    return null;
  }
  const closeBraceIdx = skipBalancedBlock(tokens, openBraceIdx, "{", "}");
  if (
    closeBraceIdx <= openBraceIdx + 1 ||
    tokens[closeBraceIdx]?.type !== "punct" ||
    tokens[closeBraceIdx].value !== "}"
  ) {
    return null;
  }

  const entries = [];
  let cur = openBraceIdx + 1;
  while (cur < closeBraceIdx) {
    if (entries.length >= 3) {
      return null;
    }
    const key = readLocationPropKey(tokens[cur]);
    if (!key) {
      return null;
    }
    if (tokens[cur + 1]?.type !== "punct" || tokens[cur + 1].value !== ":") {
      return null;
    }
    const valStart = cur + 2;
    let scan = valStart;
    let bd = 0;
    let pd = 0;
    let kd = 0;
    while (scan < closeBraceIdx) {
      const t = tokens[scan];
      if (bd === 0 && pd === 0 && kd === 0 && t.type === "punct" && t.value === ",") {
        break;
      }
      if (t.type === "punct") {
        if (t.value === "{") bd += 1;
        else if (t.value === "}") bd = Math.max(0, bd - 1);
        else if (t.value === "(") pd += 1;
        else if (t.value === ")") pd = Math.max(0, pd - 1);
        else if (t.value === "[") kd += 1;
        else if (t.value === "]") kd = Math.max(0, kd - 1);
      }
      scan += 1;
    }
    const valEnd = scan - 1;
    if (valEnd < valStart) {
      return null;
    }
    entries.push({ key, valStart, valEnd });
    cur = scan < closeBraceIdx && tokens[scan].type === "punct" && tokens[scan].value === "," ? scan + 1 : scan;
  }

  if (entries.length !== 3) {
    return null;
  }
  const [fileEntry, lineEntry, colEntry] = entries;
  if (fileEntry.key !== "filename") {
    return null;
  }
  if (lineEntry.key !== "line" || lineEntry.valStart !== lineEntry.valEnd) {
    return null;
  }
  if ((colEntry.key !== "col" && colEntry.key !== "column") || colEntry.valStart !== colEntry.valEnd) {
    return null;
  }
  if (!isCompilerLocationFileExpr(tokens, fileEntry.valStart, fileEntry.valEnd)) {
    return null;
  }
  const lineTok = tokens[lineEntry.valStart];
  const colTok = tokens[colEntry.valStart];
  if (!isNonNegIntegerToken(lineTok, code) || !isNonNegIntegerToken(colTok, code)) {
    return null;
  }
  return { closeBraceIdx, lineTok, colTok };
}

function normalizeSliceForFingerprint(code, tokens, startIdx, endIdx, hoistedLocationNorm = null) {
  const sliceStart = tokens[startIdx].start;
  const sliceEnd = tokens[endIdx].end;
  let out = "";
  let cursor = sliceStart;
  let changed = false;

  for (let k = startIdx; k <= endIdx; k += 1) {
    const tok = tokens[k];
    if (tok.type === "punct" && tok.value === "{") {
      const match = matchCallerLocationObject(tokens, k, code);
      if (match && match.closeBraceIdx <= endIdx) {
        out += code.slice(cursor, match.lineTok.start);
        out += "0";
        out += code.slice(match.lineTok.end, match.colTok.start);
        out += "0";
        cursor = match.colTok.end;
        changed = true;
        k = match.closeBraceIdx;
        continue;
      }
    }
    if (hoistedLocationNorm && tok.type === "ident" && hoistedLocationNorm.has(tok.value)) {
      const prev = k > startIdx ? tokens[k - 1] : null;
      const next = k < endIdx ? tokens[k + 1] : null;
      const isMemberProp = prev && prev.type === "punct" && prev.value === ".";
      const isObjectKey = next && next.type === "punct" && next.value === ":";
      if (!isMemberProp && !isObjectKey) {
        out += code.slice(cursor, tok.start);
        out += hoistedLocationNorm.get(tok.value);
        cursor = tok.end;
        changed = true;
      }
    }
  }

  if (!changed) {
    return code.slice(sliceStart, sliceEnd);
  }
  out += code.slice(cursor, sliceEnd);
  return out;
}

function collectTopLevelDeclarations(code, tokens) {
  const decls = new Map();
  const pendingMutations = new Map();
  const opaqueInitChunks = [];

  const addDecl = (name, startIdx, endIdx, idents, hasRefreshMarker) => {
    const start = tokens[startIdx].start;
    const end = tokens[endIdx].end;
    const existing = decls.get(name);
    if (existing) {
      existing.extraStmts.push({ start, end, startIdx, endIdx });
      for (const ref of idents) {
        existing.idents.add(ref);
      }
      if (hasRefreshMarker) {
        existing.hasRefreshMarker = true;
      }
    } else {
      decls.set(name, {
        start,
        end,
        startIdx,
        endIdx,
        idents,
        hasRefreshMarker,
        extraStmts: [],
      });
    }
  };

  let i = 0;
  let braceDepth = 0;
  let parenDepth = 0;
  let bracketDepth = 0;

  while (i < tokens.length) {
    const tok = tokens[i];
    if (braceDepth !== 0 || parenDepth !== 0 || bracketDepth !== 0) {
      if (tok.type === "punct") {
        if (tok.value === "{") braceDepth += 1;
        else if (tok.value === "}") braceDepth = Math.max(0, braceDepth - 1);
        else if (tok.value === "(") parenDepth += 1;
        else if (tok.value === ")") parenDepth = Math.max(0, parenDepth - 1);
        else if (tok.value === "[") bracketDepth += 1;
        else if (tok.value === "]") bracketDepth = Math.max(0, bracketDepth - 1);
      }
      i += 1;
      continue;
    }

    if (tok.type === "punct" && tok.value === ";") {
      i += 1;
      continue;
    }

    if (
      tok.type === "ident" &&
      tok.value === "import" &&
      !(
        i + 1 < tokens.length &&
        tokens[i + 1].type === "punct" &&
        (tokens[i + 1].value === "(" || tokens[i + 1].value === ".")
      )
    ) {
      const stmtStartIdx = i;
      let endIdx = i;
      while (endIdx < tokens.length) {
        if (tokens[endIdx].type === "punct" && tokens[endIdx].value === ";") {
          break;
        }
        if (
          endIdx > stmtStartIdx &&
          tokens[endIdx].hadNewlineBefore &&
          tokens[endIdx - 1].type === "literal" &&
          tokens[endIdx - 1].value === "string"
        ) {
          endIdx -= 1;
          break;
        }
        endIdx += 1;
      }
      const clampedEnd = Math.min(endIdx, tokens.length - 1);
      let j = stmtStartIdx + 1;
      if (j < clampedEnd && tokens[j].type === "ident" && tokens[j].value !== "from") {
        addDecl(tokens[j].value, stmtStartIdx, clampedEnd, new Set(), false);
        j += 1;
        if (j < clampedEnd && tokens[j].type === "punct" && tokens[j].value === ",") {
          j += 1;
        }
      }
      if (j < clampedEnd && tokens[j].type === "punct" && tokens[j].value === "*") {
        if (
          j + 2 < clampedEnd &&
          tokens[j + 1].type === "ident" &&
          tokens[j + 1].value === "as" &&
          tokens[j + 2].type === "ident"
        ) {
          addDecl(tokens[j + 2].value, stmtStartIdx, clampedEnd, new Set(), false);
        }
      } else if (j < clampedEnd && tokens[j].type === "punct" && tokens[j].value === "{") {
        const closeBrace = skipBalancedBlock(tokens, j, "{", "}");
        let k = j + 1;
        while (k < closeBrace) {
          if (tokens[k].type === "ident") {
            let local = tokens[k].value;
            if (
              k + 2 < closeBrace &&
              tokens[k + 1].type === "ident" &&
              tokens[k + 1].value === "as" &&
              tokens[k + 2].type === "ident"
            ) {
              local = tokens[k + 2].value;
              k += 3;
            } else {
              k += 1;
            }
            addDecl(local, stmtStartIdx, clampedEnd, new Set(), false);
          } else {
            k += 1;
          }
        }
      }
      i = clampedEnd + 1;
      continue;
    }

    let declIdx = i;
    const isExport = tok.type === "ident" && tok.value === "export";
    if (isExport) {
      const t1 = tokens[i + 1];
      if (!t1) {
        i += 1;
        continue;
      }
      // `export declare ...` (TypeScript ambient declaration)
      if (t1.type === "ident" && t1.value === "declare") {
        i = findTopLevelStatementEnd(tokens, i) + 1;
        continue;
      }
      // `export { ... } [from "..."];`
      if (t1.type === "punct" && t1.value === "{") {
        let k = skipBalancedBlock(tokens, i + 1, "{", "}") + 1;
        if (k < tokens.length && tokens[k].type === "ident" && tokens[k].value === "from") {
          k += 1;
          if (k < tokens.length && tokens[k].type === "literal" && tokens[k].value === "string") {
            k += 1;
          }
        }
        if (k < tokens.length && tokens[k].type === "punct" && tokens[k].value === ";") {
          k += 1;
        }
        i = k;
        continue;
      }
      // `export * [as ns] from "...";`
      if (t1.type === "punct" && t1.value === "*") {
        let k = i + 2;
        if (k < tokens.length && tokens[k].type === "ident" && tokens[k].value === "as") {
          k += 2;
        }
        if (k < tokens.length && tokens[k].type === "ident" && tokens[k].value === "from") {
          k += 1;
          if (k < tokens.length && tokens[k].type === "literal" && tokens[k].value === "string") {
            k += 1;
          }
        }
        if (k < tokens.length && tokens[k].type === "punct" && tokens[k].value === ";") {
          k += 1;
        }
        i = k;
        continue;
      }
      declIdx += 1;
      if (
        declIdx < tokens.length &&
        tokens[declIdx].type === "ident" &&
        tokens[declIdx].value === "default"
      ) {
        declIdx += 1;
      }
    }

    if (declIdx < tokens.length && tokens[declIdx].type === "ident") {
      let cur = declIdx;
      if (
        tokens[cur].value === "async" &&
        cur + 1 < tokens.length &&
        tokens[cur + 1].type === "ident" &&
        tokens[cur + 1].value === "function" &&
        !tokens[cur + 1].hadNewlineBefore
      ) {
        cur += 1;
      }

      if (tokens[cur].value === "function") {
        let nameIdx = cur + 1;
        if (nameIdx < tokens.length && tokens[nameIdx].type === "punct" && tokens[nameIdx].value === "*") {
          nameIdx += 1;
        }
        if (nameIdx < tokens.length && tokens[nameIdx].type === "ident") {
          const fnName = tokens[nameIdx].value;
          let scan = nameIdx + 1;
          if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === "(") {
            scan = skipBalancedBlock(tokens, scan, "(", ")") + 1;
          }
          if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === "{") {
            const closeBrace = skipBalancedBlock(tokens, scan, "{", "}");
            const { idents, hasRefreshMarker } = scanTokenRange(tokens, nameIdx + 1, closeBrace);
            idents.delete(fnName);
            addDecl(
              fnName,
              declIdx,
              closeBrace,
              idents,
              hasRefreshMarker
            );
            i = closeBrace + 1;
            continue;
          }
        }
      }

      if (tokens[cur].value === "class") {
        const nameIdx = cur + 1;
        if (nameIdx < tokens.length && tokens[nameIdx].type === "ident") {
          const clsName = tokens[nameIdx].value;
          let scan = nameIdx + 1;
          while (scan < tokens.length && !(tokens[scan].type === "punct" && tokens[scan].value === "{")) {
            scan += 1;
          }
          if (scan < tokens.length) {
            const closeBrace = skipBalancedBlock(tokens, scan, "{", "}");
            const { idents, hasRefreshMarker } = scanTokenRange(tokens, nameIdx + 1, closeBrace);
            idents.delete(clsName);
            addDecl(
              clsName,
              declIdx,
              closeBrace,
              idents,
              hasRefreshMarker
            );
            i = closeBrace + 1;
            continue;
          }
        }
      }

      if (tokens[cur].value === "const" || tokens[cur].value === "let" || tokens[cur].value === "var") {
        let scan = cur + 1;
        let sawUnsupportedBinding = false;
        while (scan < tokens.length) {
          const bindTok = tokens[scan];
          if (bindTok.type !== "ident") {
            sawUnsupportedBinding = true;
            break;
          }
          const bindName = bindTok.value;
          const bindStartIdx = scan;
          scan += 1;
          let bd = 0;
          let pd = 0;
          let kd = 0;
          let endIdx = scan - 1;
          while (scan < tokens.length) {
            const t = tokens[scan];
            if (bd === 0 && pd === 0 && kd === 0) {
              if (t.type === "punct" && (t.value === ";" || t.value === ",")) {
                break;
              }
              if (
                scan > bindStartIdx &&
                t.hadNewlineBefore &&
                !isAsiContinuationAcrossNewline(tokens[scan - 1], t)
              ) {
                break;
              }
            }
            if (t.type === "punct") {
              if (t.value === "{") bd += 1;
              else if (t.value === "}") bd = Math.max(0, bd - 1);
              else if (t.value === "(") pd += 1;
              else if (t.value === ")") pd = Math.max(0, pd - 1);
              else if (t.value === "[") kd += 1;
              else if (t.value === "]") kd = Math.max(0, kd - 1);
            }
            endIdx = scan;
            scan += 1;
          }
          const { idents, hasRefreshMarker } = scanTokenRange(tokens, bindStartIdx + 1, endIdx);
          idents.delete(bindName);
          addDecl(
            bindName,
            bindStartIdx,
            endIdx,
            idents,
            hasRefreshMarker
          );
          if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === ",") {
            scan += 1;
            continue;
          }
          if (scan < tokens.length && tokens[scan].type === "punct" && tokens[scan].value === ";") {
            scan += 1;
          }
          break;
        }
        if (sawUnsupportedBinding) {
          const stmtEndIdx = findTopLevelStatementEnd(tokens, scan);
          const { idents, hasRefreshMarker } = scanTokenRange(tokens, cur, stmtEndIdx);
          opaqueInitChunks.push({
            start: tokens[cur].start,
            end: tokens[stmtEndIdx].end,
            startIdx: cur,
            endIdx: stmtEndIdx,
            idents,
            hasRefreshMarker,
          });
          i = stmtEndIdx + 1;
        } else {
          i = Math.max(i + 1, scan);
        }
        continue;
      }

      // `export default <ident>;` references an already-declared binding without mutating state.
      if (isExport && declIdx === i + 2) {
        const afterIdent = tokens[declIdx + 1];
        if (
          !afterIdent ||
          (afterIdent.type === "punct" && afterIdent.value === ";") ||
          afterIdent.hadNewlineBefore
        ) {
          i = afterIdent && afterIdent.type === "punct" && afterIdent.value === ";" ? declIdx + 2 : declIdx + 1;
          continue;
        }
      }
    }

    // Any other top-level statement (e.g. `STATIC_A = ...;`, `Object.assign(A, ...);`,
    // `__rt._bv_enable;`, `"use client";`, or arbitrary `init_foo();`).
    const stmtEndIdx = findTopLevelStatementEnd(tokens, i);
    const exprEndIdx =
      tokens[stmtEndIdx].type === "punct" && tokens[stmtEndIdx].value === ";"
        ? stmtEndIdx - 1
        : stmtEndIdx;

    if (!isHarmlessTopLevelExpr(tokens, i, exprEndIdx)) {
      const targetIdent = !isExport ? extractMutationTargetIdent(tokens, i, exprEndIdx) : null;
      const { idents, hasRefreshMarker } = scanTokenRange(tokens, i, exprEndIdx);
      const chunk = {
        start: tokens[i].start,
        end: tokens[stmtEndIdx].end,
        startIdx: i,
        endIdx: stmtEndIdx,
        idents,
        hasRefreshMarker,
      };
      if (targetIdent) {
        chunk.idents.delete(targetIdent);
        let list = pendingMutations.get(targetIdent);
        if (!list) {
          list = [];
          pendingMutations.set(targetIdent, list);
        }
        list.push(chunk);
      } else {
        opaqueInitChunks.push(chunk);
      }
    }

    i = stmtEndIdx + 1;
  }

  for (const [targetIdent, mutations] of pendingMutations.entries()) {
    const decl = decls.get(targetIdent);
    if (decl) {
      for (const mut of mutations) {
        decl.extraStmts.push({
          start: mut.start,
          end: mut.end,
          startIdx: mut.startIdx,
          endIdx: mut.endIdx,
        });
        for (const ref of mut.idents) {
          decl.idents.add(ref);
        }
        if (mut.hasRefreshMarker) {
          decl.hasRefreshMarker = true;
        }
      }
    } else {
      for (const mut of mutations) {
        opaqueInitChunks.push(mut);
      }
    }
  }

  return { decls, opaqueInitChunks };
}

/**
 * Computes deterministic per-export SHA-256 fingerprints for all non-component exports in `code`,
 * tracing each export's transitive non-component helper/constant declarations (including two-phase
 * top-level static assignments and any opaque module-init statements) while stopping at React
 * component boundaries (`components`, `___mires_component` factories, and `#[component]`
 * implementations containing hook-sig or refresh-register markers).
 *
 * Returns `null` when non-component exports are opaque (`export *`, anonymous `export default`)
 * or when a non-component export's declaration cannot be resolved cleanly (fail-closed).
 */
export function computeNonComponentExportFingerprints(
  code,
  preExtracted = null,
  preTokens = null,
  preComponentFactories = null
) {
  if (typeof code !== "string" || code.length === 0) {
    return Object.create(null);
  }
  let sharedTokens = Array.isArray(preTokens) ? preTokens : null;
  const getTokens = () => {
    if (!sharedTokens) {
      sharedTokens = tokenizeJs(code);
    }
    return sharedTokens;
  };

  const extracted = preExtracted ?? extractModuleExports(code, getTokens());
  if (extracted.hasOpaqueNonComponentExports) {
    return null;
  }
  if (!extracted.nonComponentExports || extracted.nonComponentExports.length === 0) {
    return Object.create(null);
  }

  const tokens = getTokens();
  const { decls, opaqueInitChunks } = collectTopLevelDeclarations(code, tokens);
  const componentStopSet = new Set();
  const exportedLocalNames = new Set();
  for (const comp of extracted.components) {
    if (comp && typeof comp.localName === "string") {
      componentStopSet.add(comp.localName);
      exportedLocalNames.add(comp.localName);
    }
  }
  for (const exp of extracted.nonComponentExports) {
    if (exp && typeof exp.localName === "string" && !exp.from) {
      exportedLocalNames.add(exp.localName);
    }
  }
  const factories = Array.isArray(preComponentFactories)
    ? preComponentFactories
    : extractMiresComponentFactories(code, tokens);
  for (const factory of factories) {
    componentStopSet.add(factory);
  }
  for (const [name, decl] of decls.entries()) {
    if (decl.hasRefreshMarker) {
      componentStopSet.add(name);
    }
  }

  // Detect compiler-hoisted Rust caller `Location` bindings (e.g. `const $hc_h1234 = { filename: $fn_h01, line: 42, col: 9 }`)
  // so shifting line/col numbers does not bust non-component export fingerprints even when the
  // hoisted constant's content-hashed identifier changes.
  const hoistedLocationNorm = new Map();
  for (const [name, decl] of decls.entries()) {
    if (
      exportedLocalNames.has(name) ||
      decl.extraStmts.length > 0 ||
      !HOISTED_LOCATION_BINDING_RE.test(name)
    ) {
      continue;
    }
    const rhsStart = decl.startIdx + 2;
    if (
      rhsStart <= decl.endIdx &&
      tokens[decl.startIdx]?.type === "ident" &&
      tokens[decl.startIdx].value === name &&
      tokens[decl.startIdx + 1]?.type === "punct" &&
      tokens[decl.startIdx + 1].value === "="
    ) {
      const match = matchCallerLocationObject(tokens, rhsStart, code);
      if (match && match.closeBraceIdx === decl.endIdx) {
        hoistedLocationNorm.set(
          name,
          normalizeSliceForFingerprint(code, tokens, rhsStart, decl.endIdx)
        );
      }
    }
  }
  const hoistedLocMap = hoistedLocationNorm.size > 0 ? hoistedLocationNorm : null;

  const fingerprints = Object.create(null);
  for (const exp of extracted.nonComponentExports) {
    if (!exp || typeof exp.exportName !== "string") {
      return null;
    }
    if (typeof exp.from === "string" && exp.from.length > 0) {
      fingerprints[exp.exportName] = crypto
        .createHash("sha256")
        .update(`reexport\0${exp.from}\0${exp.localName}`)
        .digest("hex");
      continue;
    }
    if (!decls.has(exp.localName)) {
      return null;
    }
    const visited = new Set();
    const queue = [exp.localName];
    for (const chunk of opaqueInitChunks) {
      for (const ref of chunk.idents) {
        if (!componentStopSet.has(ref) && decls.has(ref)) {
          queue.push(ref);
        }
      }
    }
    while (queue.length > 0) {
      const cur = queue.pop();
      if (visited.has(cur) || (cur !== exp.localName && componentStopSet.has(cur))) {
        continue;
      }
      const decl = decls.get(cur);
      if (!decl) {
        continue;
      }
      visited.add(cur);
      for (const ref of decl.idents) {
        if (!visited.has(ref) && !componentStopSet.has(ref) && decls.has(ref)) {
          queue.push(ref);
        }
      }
    }
    const sorted = Array.from(visited).sort();
    const hasher = crypto.createHash("sha256");
    for (const name of sorted) {
      if (hoistedLocMap && hoistedLocMap.has(name)) {
        continue;
      }
      const decl = decls.get(name);
      hasher.update(name);
      hasher.update("\0");
      hasher.update(
        normalizeSliceForFingerprint(code, tokens, decl.startIdx, decl.endIdx, hoistedLocMap)
      );
      hasher.update("\0");
      for (const stmt of decl.extraStmts) {
        hasher.update(
          normalizeSliceForFingerprint(code, tokens, stmt.startIdx, stmt.endIdx, hoistedLocMap)
        );
        hasher.update("\0");
      }
    }
    if (opaqueInitChunks.length > 0) {
      hasher.update("\0__opaque_init__\0");
      for (const chunk of opaqueInitChunks) {
        hasher.update(
          normalizeSliceForFingerprint(code, tokens, chunk.startIdx, chunk.endIdx, hoistedLocMap)
        );
        hasher.update("\0");
      }
    }
    fingerprints[exp.exportName] = hasher.digest("hex");
  }

  return fingerprints;
}

export function nonComponentFingerprintsEqual(prevMap, nextMap) {
  if (!prevMap || !nextMap) {
    return false;
  }
  const prevKeys = Object.keys(prevMap);
  const nextKeys = Object.keys(nextMap);
  if (prevKeys.length !== nextKeys.length) {
    return false;
  }
  for (const key of prevKeys) {
    if (!Object.prototype.hasOwnProperty.call(nextMap, key) || prevMap[key] !== nextMap[key]) {
      return false;
    }
  }
  return true;
}

/**
 * Appends a React Fast Refresh HMR registration and acceptance footer to an emitted ESM module
 * without shifting original source-map line numbers.
 */
export function wrapWithReactRefresh(code, moduleId, options = {}) {
  const refreshRuntimeId = normalizeRefreshRuntimeId(options.refreshRuntimeId);
  const hasPreExtractedExports =
    Array.isArray(options.components) &&
    Array.isArray(options.nonComponentExports) &&
    typeof options.hasOpaqueNonComponentExports === "boolean";
  const hasPreFactories = Array.isArray(options.componentFactories);
  const hasPreFingerprints = options !== null && typeof options === "object" && "nonComponentFingerprints" in options;

  let sharedTokens = null;
  const getTokens = () => {
    if (!sharedTokens) {
      sharedTokens = typeof code === "string" && code.length > 0 ? tokenizeJs(code) : [];
    }
    return sharedTokens;
  };

  const extracted = hasPreExtractedExports ? null : extractModuleExports(code, getTokens());
  const components = Array.isArray(options.components)
    ? options.components
    : extracted.components;
  const nonComponentExports = Array.isArray(options.nonComponentExports)
    ? options.nonComponentExports
    : extracted.nonComponentExports;
  const hasOpaqueNonComponentExports =
    typeof options.hasOpaqueNonComponentExports === "boolean"
      ? options.hasOpaqueNonComponentExports
      : extracted.hasOpaqueNonComponentExports;
  const componentFactories = hasPreFactories
    ? options.componentFactories
    : extractMiresComponentFactories(code, getTokens());
  const hookSignatures = extractMiresHookSignatures(code);
  const nonComponentFingerprints = hasPreFingerprints
    ? options.nonComponentFingerprints
    : computeNonComponentExportFingerprints(
        code,
        {
          components,
          nonComponentExports,
          hasOpaqueNonComponentExports,
        },
        sharedTokens,
        componentFactories
      );

  const reexportImports = [];
  const reexportBindings = new Map();
  const resolvedComponents = [];
  const resolvedNonComponents = [];
  let reexpCounter = 0;

  const resolveBinding = (entry) => {
    if (!entry || !isValidIdentifier(entry.localName)) {
      return null;
    }
    if (typeof entry.from === "string" && entry.from.length > 0) {
      const key = `${entry.from}\0${entry.localName}`;
      let binding = reexportBindings.get(key);
      if (!binding) {
        binding = `__miresReexp_${reexpCounter}`;
        reexpCounter += 1;
        reexportBindings.set(key, binding);
        reexportImports.push(
          `import { ${entry.localName} as ${binding} } from ${JSON.stringify(entry.from)};`
        );
      }
      return binding;
    }
    return entry.localName;
  };

  for (const comp of components) {
    const binding = resolveBinding(comp);
    if (!binding) {
      continue;
    }
    resolvedComponents.push({
      binding,
      localName: comp.localName,
      exportName: comp.exportName,
    });
  }

  for (const nonComp of nonComponentExports) {
    const binding = resolveBinding(nonComp);
    if (!binding) {
      continue;
    }
    resolvedNonComponents.push({
      binding,
      exportName: nonComp.exportName,
    });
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
    "  const __miresPrevComps = Object.create(null);",
    "  const __miresPrevNonComps = Object.create(null);",
    `  const __miresHasOpaqueNonComps = ${hasOpaqueNonComponentExports ? "true" : "false"};`,
    `  const __miresNonCompDigestStore = (globalThis.__miresHmrNonCompDigests ??= Object.create(null));`,
    `  const __miresOwnNonCompDigests = ${nonComponentFingerprints ? `Object.assign(Object.create(null), ${JSON.stringify(nonComponentFingerprints)})` : "null"};`,
    `  __miresNonCompDigestStore[${JSON.stringify(moduleId)}] = __miresOwnNonCompDigests;`,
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
      "    } else {",
      `      __miresPrevNonComps[${JSON.stringify(exportName)}] = ${binding};`,
      "    }"
    );
  }

  for (const { binding, exportName } of resolvedNonComponents) {
    lines.push(`    __miresPrevNonComps[${JSON.stringify(exportName)}] = ${binding};`);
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
    `    const __miresNextNonCompDigests = __miresNonCompDigestStore[${JSON.stringify(moduleId)}];`,
    "    const __miresHasFreshDigests = Boolean(__miresOwnNonCompDigests && __miresNextNonCompDigests && __miresNextNonCompDigests !== __miresOwnNonCompDigests);",
    "    const __miresNonCompExportChanged = (__k) => {",
    "      if (!Object.prototype.hasOwnProperty.call(__nextExports, __k)) return true;",
    "      if (__miresHasFreshDigests && Object.prototype.hasOwnProperty.call(__miresOwnNonCompDigests, __k) && Object.prototype.hasOwnProperty.call(__miresNextNonCompDigests, __k)) {",
    "        return __miresOwnNonCompDigests[__k] !== __miresNextNonCompDigests[__k];",
    "      }",
    "      return !Object.is(__miresPrevNonComps[__k], __nextExports[__k]);",
    "    };",
    "    let __miresChangedNonComp = __miresHasOpaqueNonComps ? \"*\" : null;",
    "    if (!__miresChangedNonComp) {",
    "      for (const __k of Object.keys(__miresPrevNonComps)) {",
    "        if (__miresNonCompExportChanged(__k)) {",
    "          __miresChangedNonComp = __k;",
    "          break;",
    "        }",
    "      }",
    "    }",
    "    if (!__miresChangedNonComp) {",
    "      for (const __k of Object.keys(__nextExports)) {",
    "        if (__k === \"__esModule\" || __k in __miresPrevComps || __k in __miresPrevNonComps) continue;",
    "        if (!__miresIsReactComponent(__nextExports[__k])) {",
    "          __miresChangedNonComp = __k;",
    "          break;",
    "        }",
    "      }",
    "    }",
    "    const __miresCanInvalidate = typeof import.meta.hot.invalidate === \"function\";",
    "    if (typeof __miresRefreshRuntime?.performReactRefresh === \"function\") {",
    "      if (__miresChangedNonComp && __miresCanInvalidate) {",
    "        import.meta.hot.invalidate(`Could not Fast Refresh (non-component export \"${__miresChangedNonComp}\" changed)`);",
    "        return;",
    "      }",
    "      __miresRefreshRuntime.performReactRefresh();",
    "    } else if (typeof __miresRefreshRuntime?.validateRefreshBoundaryAndEnqueueUpdate === \"function\") {",
    "      const __keys = Object.keys(__miresPrevComps);",
    "      let __prevBoundary = Object.assign(Object.create(null), __miresPrevComps);",
    "      let __nextBoundary = Object.create(null);",
    "      if (__keys.length > 0) {",
    "        for (const __k of __keys) {",
    "          if (Object.prototype.hasOwnProperty.call(__nextExports, __k)) __nextBoundary[__k] = __nextExports[__k];",
    "        }",
    "      } else if (__miresRegisteredAny) {",
    "        const MiresInternalBoundary = function MiresInternalBoundary() {};",
    "        __prevBoundary = Object.assign(Object.create(null), { MiresInternalBoundary });",
    "        __nextBoundary = Object.assign(Object.create(null), { MiresInternalBoundary });",
    "      }",
    "      if (__miresChangedNonComp && __miresCanInvalidate) {",
    "        for (const __k of Object.keys(__miresPrevNonComps)) {",
    "          if (__miresNonCompExportChanged(__k)) {",
    "            __prevBoundary[__k] = __miresPrevNonComps[__k];",
    "            if (Object.prototype.hasOwnProperty.call(__nextExports, __k)) __nextBoundary[__k] = __nextExports[__k];",
    "          }",
    "        }",
    "        for (const __k of Object.keys(__nextExports)) {",
    "          if (__k === \"__esModule\" || __k in __prevBoundary) continue;",
    "          if (!__miresIsReactComponent(__nextExports[__k])) {",
    "            __nextBoundary[__k] = __nextExports[__k];",
    "          }",
    "        }",
    "      }",
    `      const __msg = __miresRefreshRuntime.validateRefreshBoundaryAndEnqueueUpdate(${JSON.stringify(moduleId)}, __prevBoundary, __nextBoundary);`,
    "      if ((__msg || __miresChangedNonComp) && __miresCanInvalidate) {",
    "        import.meta.hot.invalidate(__msg || `Could not Fast Refresh (non-component export \"${__miresChangedNonComp}\" changed)`);",
    "      }",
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
