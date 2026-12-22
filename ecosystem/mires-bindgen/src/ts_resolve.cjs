"use strict";

const fs = require("fs");
const path = require("path");
const Module = require("module");

const entryArg = process.argv[2];
const reactFlag = process.argv[3] === "1";

if (!entryArg) {
  process.exit(2);
}

const entryPath = path.resolve(entryArg);
if (!fs.existsSync(entryPath)) {
  process.exit(2);
}

function loadTypeScript(targetPath) {
  // Node already walks ancestor node_modules directories for each anchor.
  for (const anchor of [targetPath, path.join(process.cwd(), "package.json")]) {
    const load = Module.createRequire(anchor);
    for (const pkg of ["typescript", "@typescript/typescript6"]) {
      try {
        const api = load(pkg);
        if (api && typeof api.createProgram === "function" && api.ScriptTarget) return api;
      } catch (error) {
        if (
          ![
            "MODULE_NOT_FOUND",
            "ERR_REQUIRE_ESM",
            "ERR_PACKAGE_PATH_NOT_EXPORTED",
            "ERR_PACKAGE_IMPORT_NOT_DEFINED",
          ].includes(error && error.code)
        ) {
          throw error;
        }
      }
    }
  }
  console.error("TypeScript compiler API unavailable. For TypeScript 7, install @typescript/typescript6 as a dev dependency.");
  process.exit(2);
}

const ts = loadTypeScript(entryPath);

function loadTsConfigOptions(targetPath) {
  const configPath = ts.findConfigFile(
    path.dirname(targetPath),
    ts.sys.fileExists,
    "tsconfig.json"
  );
  if (!configPath) return null;

  const normEntry = path.resolve(targetPath);
  const visited = new Set();

  function readConfig(cfgPath) {
    const resolved = path.resolve(cfgPath);
    if (visited.has(resolved)) return null;
    visited.add(resolved);
    try {
      const read = ts.readConfigFile(resolved, ts.sys.readFile);
      if (!read || read.error || !read.config) return null;
      const basePath = path.dirname(resolved);
      const parsed = ts.parseJsonConfigFileContent(
        read.config,
        ts.sys,
        basePath,
        undefined,
        resolved
      );
      return { config: read.config, parsed, basePath };
    } catch {
      return null;
    }
  }

  function hasPathOptions(opts) {
    if (!opts) return false;
    return Boolean(
      (opts.paths && Object.keys(opts.paths).length > 0) ||
        opts.baseUrl ||
        (opts.rootDirs && opts.rootDirs.length > 0)
    );
  }

  function resolveRefConfigPath(basePath, refPath) {
    const full = path.resolve(basePath, refPath);
    if (ts.sys.fileExists(full)) return full;
    const withJson = `${full}.json`;
    if (ts.sys.fileExists(withJson)) return withJson;
    const inDir = path.join(full, "tsconfig.json");
    if (ts.sys.fileExists(inDir)) return inDir;
    return null;
  }

  const root = readConfig(configPath);
  if (!root) return null;
  if (hasPathOptions(root.parsed.options)) {
    return root;
  }

  // Composite/Vite templates often keep `paths`/`baseUrl` in referenced configs (e.g. `tsconfig.app.json`).
  const refs = [];
  const queue = [root];
  while (queue.length > 0) {
    const cur = queue.shift();
    const rawRefs =
      (cur.parsed.projectReferences && cur.parsed.projectReferences.map((r) => r.path)) ||
      (Array.isArray(cur.config.references)
        ? cur.config.references.map((r) => r && r.path).filter(Boolean)
        : []);
    for (const refPath of rawRefs) {
      const resolvedRef = resolveRefConfigPath(cur.basePath, refPath);
      if (!resolvedRef) continue;
      const refCfg = readConfig(resolvedRef);
      if (!refCfg) continue;
      refs.push(refCfg);
      queue.push(refCfg);
    }
  }

  const includesEntry = (cfg) =>
    Array.isArray(cfg.parsed.fileNames) &&
    cfg.parsed.fileNames.some((f) => path.resolve(f) === normEntry);

  return (
    refs.find((c) => includesEntry(c) && hasPathOptions(c.parsed.options)) ||
    refs.find((c) => hasPathOptions(c.parsed.options)) ||
    refs.find((c) => includesEntry(c)) ||
    root
  );
}

const compilerOptions = {
  target: ts.ScriptTarget.ESNext,
  module: ts.ModuleKind.ESNext,
  moduleResolution: ts.ModuleResolutionKind.Bundler,
  allowJs: false,
  skipLibCheck: true,
  skipDefaultLibCheck: true,
  noEmit: true,
  strictNullChecks: true,
  esModuleInterop: true,
  allowSyntheticDefaultImports: true,
  jsx: ts.JsxEmit.ReactJSX,
};

const loadedTsConfig = loadTsConfigOptions(entryPath);
if (loadedTsConfig && loadedTsConfig.parsed && loadedTsConfig.parsed.options) {
  const cfgOpts = loadedTsConfig.parsed.options;
  if (cfgOpts.baseUrl) {
    compilerOptions.baseUrl = cfgOpts.baseUrl;
  }
  if (cfgOpts.paths) {
    compilerOptions.paths = cfgOpts.paths;
    compilerOptions.pathsBasePath = cfgOpts.pathsBasePath || loadedTsConfig.basePath;
  }
  if (cfgOpts.rootDirs) {
    compilerOptions.rootDirs = cfgOpts.rootDirs;
  }
  if (
    cfgOpts.moduleResolution !== undefined &&
    cfgOpts.moduleResolution !== ts.ModuleResolutionKind.Classic
  ) {
    compilerOptions.moduleResolution = cfgOpts.moduleResolution;
  }
}

const program = ts.createProgram([entryPath], compilerOptions);
const checker = program.getTypeChecker();
const sourceFile = program.getSourceFile(entryPath);
if (!sourceFile) {
  console.error(`TypeScript failed to load source file "${entryPath}".`);
  process.exit(2);
}

// If `sourceFile` references external modules or namespaces (e.g. `import * as React from "react"`
// or `JSX.Element`) that could not be resolved from `node_modules`, TypeScript collapses those
// imported types to `any` (`errorType`). Decline cleanly so `mires-bindgen` falls back to its
// pure-Rust structural `.d.ts` parser (or reports the error on `.ts`/`.tsx` source files) instead
// of emitting degraded `any` / non-component bindings.
if (sourceFile.resolvedModules && typeof sourceFile.resolvedModules.forEach === "function") {
  const missingModules = [];
  sourceFile.resolvedModules.forEach((resolved, moduleName) => {
    if (!resolved || !resolved.resolvedModule) {
      missingModules.push(moduleName);
    }
  });
  if (missingModules.length > 0) {
    console.error(
      `Could not resolve imported module(s): ${missingModules.map((m) => `"${m}"`).join(", ")}`
    );
    process.exit(2);
  }
}
const semanticDiags = program.getSemanticDiagnostics(sourceFile);
const unresolved = semanticDiags.find((d) => d.code === 2307 || d.code === 2503);
if (unresolved) {
  console.error(ts.flattenDiagnosticMessageText(unresolved.messageText, "\n"));
  process.exit(2);
}

const moduleSym = checker.getSymbolAtLocation(sourceFile);
if (!moduleSym) {
  console.error("Ambient declarations require the Rust resolver.");
  process.exit(2);
}

const rawExports = checker.getExportsOfModule(moduleSym);
if (!rawExports || rawExports.length === 0) {
  console.error(`No exported declarations found in "${entryPath}".`);
  process.exit(2);
}

const REF_FORMAT_FLAGS =
  ts.TypeFormatFlags.NoTruncation |
  ts.TypeFormatFlags.UseAliasDefinedOutsideCurrentScope |
  ts.TypeFormatFlags.WriteArrayAsGenericType;

const ALIAS_RHS_FORMAT_FLAGS = REF_FORMAT_FLAGS | ts.TypeFormatFlags.InTypeAlias;

const BUILTIN_GLOBAL_TYPES = new Set([
  "Array",
  "ReadonlyArray",
  "Promise",
  "PromiseLike",
  "Uint8Array",
  "Uint8ClampedArray",
  "Uint16Array",
  "Int8Array",
  "Int16Array",
  "Int32Array",
  "Uint32Array",
  "Float32Array",
  "Float64Array",
  "BigInt64Array",
  "BigUint64Array",
  "ArrayBuffer",
  "SharedArrayBuffer",
  "ArrayBufferView",
  "DataView",
  "Date",
  "RegExp",
  "Error",
  "TypeError",
  "RangeError",
  "Map",
  "ReadonlyMap",
  "Set",
  "ReadonlySet",
  "WeakMap",
  "WeakSet",
  "Record",
  "Object",
  "Function",
  "Symbol",
  "Iterable",
  "IterableIterator",
  "Iterator",
  "AsyncIterable",
  "AsyncIterator",
  "Generator",
  "AsyncGenerator",
  "HTMLElement",
  "HTMLButtonElement",
  "HTMLInputElement",
  "HTMLTextAreaElement",
  "HTMLSelectElement",
  "HTMLFormElement",
  "HTMLAnchorElement",
  "HTMLLabelElement",
  "HTMLImageElement",
  "HTMLDivElement",
  "HTMLSpanElement",
  "HTMLCanvasElement",
  "SVGElement",
  "SVGSVGElement",
  "Element",
  "Node",
  "Text",
  "Comment",
  "Document",
  "Window",
  "Location",
  "History",
  "Storage",
  "Response",
  "Headers",
  "Event",
  "MouseEvent",
  "PointerEvent",
  "KeyboardEvent",
  "FocusEvent",
  "InputEvent",
  "DOMRect",
  "DOMRectReadOnly",
  "DOMTokenList",
  "CSSStyleDeclaration",
  "CanvasRenderingContext2D",
  "ImageData",
  "NodeList",
  "NodeListOf",
  "HTMLCollection",
  "HTMLCollectionOf",
]);

const REACT_DOM_ATTR_INTERFACES = new Set([
  "HTMLAttributes",
  "AllHTMLAttributes",
  "DOMAttributes",
  "AriaAttributes",
  "SVGAttributes",
  "SVGProps",
  "ButtonHTMLAttributes",
  "AnchorHTMLAttributes",
  "InputHTMLAttributes",
  "TextareaHTMLAttributes",
  "SelectHTMLAttributes",
  "FormHTMLAttributes",
  "LabelHTMLAttributes",
  "ImgHTMLAttributes",
  "Attributes",
  "ClassAttributes",
  "RefAttributes",
  "DetailedHTMLProps",
  "MediaHTMLAttributes",
  "TableHTMLAttributes",
  "TdHTMLAttributes",
  "ThHTMLAttributes",
  "IframeHTMLAttributes",
  "VideoHTMLAttributes",
  "AudioHTMLAttributes",
  "CanvasHTMLAttributes",
  "ScriptHTMLAttributes",
  "LinkHTMLAttributes",
  "StyleHTMLAttributes",
  "MetaHTMLAttributes",
  "OlHTMLAttributes",
  "LiHTMLAttributes",
  "FieldsetHTMLAttributes",
  "OptgroupHTMLAttributes",
  "OptionHTMLAttributes",
  "ObjectHTMLAttributes",
  "ParamHTMLAttributes",
  "SourceHTMLAttributes",
  "TrackHTMLAttributes",
  "WebViewHTMLAttributes",
  "DialogHTMLAttributes",
  "DetailsHTMLAttributes",
  "BlockquoteHTMLAttributes",
  "ColHTMLAttributes",
  "ColgroupHTMLAttributes",
  "DelHTMLAttributes",
  "InsHTMLAttributes",
  "KeygenHTMLAttributes",
  "MapHTMLAttributes",
  "MenuHTMLAttributes",
  "MeterHTMLAttributes",
  "OutputHTMLAttributes",
  "ProgressHTMLAttributes",
  "QuoteHTMLAttributes",
  "SlotHTMLAttributes",
  "TimeHTMLAttributes",
  "AreaHTMLAttributes",
  "BaseHTMLAttributes",
  "DataHTMLAttributes",
  "EmbedHTMLAttributes",
  "HtmlHTMLAttributes",
]);

const REACT_TYPE_NAMES = new Set([
  "ReactNode",
  "ReactElement",
  "ReactPortal",
  "CSSProperties",
  "Ref",
  "RefObject",
  "MutableRefObject",
  "LegacyRef",
  "ForwardedRef",
  "SyntheticEvent",
  "MouseEvent",
  "PointerEvent",
  "KeyboardEvent",
  "FocusEvent",
  "ChangeEvent",
  "FormEvent",
  "UIEvent",
  "DragEvent",
  "TouchEvent",
  "WheelEvent",
  "AnimationEvent",
  "TransitionEvent",
  "ClipboardEvent",
  "CompositionEvent",
  "MouseEventHandler",
  "PointerEventHandler",
  "KeyboardEventHandler",
  "FocusEventHandler",
  "ChangeEventHandler",
  "FormEventHandler",
  "EventHandler",
  "ReactEventHandler",
  "FC",
  "FunctionComponent",
  "ComponentType",
  "ForwardRefExoticComponent",
  "MemoExoticComponent",
  "NamedExoticComponent",
  "ExoticComponent",
  "Context",
  "Dispatch",
  "SetStateAction",
  "ElementType",
]);

const REACT_GENERIC_ARG_PRESERVE_NAMES = new Set([
  "Ref",
  "RefObject",
  "MutableRefObject",
  "LegacyRef",
  "ForwardedRef",
  "Context",
  "Dispatch",
  "SetStateAction",
  "FC",
  "FunctionComponent",
  "VFC",
  "VoidFunctionComponent",
  "SFC",
  "StatelessComponent",
  "ComponentType",
  "ForwardRefExoticComponent",
  "MemoExoticComponent",
  "NamedExoticComponent",
  "ExoticComponent",
  "LazyExoticComponent",
  "ForwardRefRenderFunction",
  "JSXElementConstructor",
  "ElementType",
  "PropsWithChildren",
  "PropsWithRef",
  "PropsWithoutRef",
  "ComponentProps",
  "ComponentPropsWithRef",
  "ComponentPropsWithoutRef",
]);

const KNOWN_HTML_TAGS = new Set([
  "a", "article", "aside", "button", "canvas", "circle", "code", "div",
  "fieldset", "footer", "form", "g", "h1", "h2", "h3", "h4", "h5", "h6",
  "header", "hr", "iframe", "img", "input", "label", "li", "line", "main",
  "nav", "ol", "option", "p", "path", "polygon", "polyline", "pre", "rect",
  "section", "select", "span", "svg", "table", "tbody", "td", "textarea",
  "tfoot", "th", "thead", "tr", "ul",
]);

function isReactTypeFile(fileName) {
  const norm = fileName.replace(/\\/g, "/");
  return (
    norm.includes("/@types/react/") ||
    norm.includes("/@types/react-dom/") ||
    norm.endsWith("/react/index.d.ts")
  );
}

function isStdLibFile(fileName) {
  const file = program.getSourceFile(fileName);
  return file && program.isSourceFileDefaultLibrary(file);
}

function isErrorType(t) {
  return Boolean(t && (t.flags & ts.TypeFlags.Any) && t.intrinsicName === "error");
}

function derefAlias(sym) {
  if (!sym) return sym;
  if (sym.flags & ts.SymbolFlags.Alias) {
    try {
      return checker.getAliasedSymbol(sym);
    } catch {
      return sym;
    }
  }
  return sym;
}

function isValidIdent(name) {
  return /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(name);
}

function formatPropName(name) {
  return isValidIdent(name) ? name : JSON.stringify(name);
}

function formatDocComment(sym, indent) {
  if (!sym) return "";
  try {
    const parts = sym.getDocumentationComment(checker);
    const text = ts.displayPartsToString(parts).trim();
    if (!text) return "";
    const lines = text.split(/\r?\n/);
    if (lines.length === 1) {
      return `${indent}/** ${lines[0].replace(/\*\//g, "* /")} */\n`;
    }
    return (
      `${indent}/**\n` +
      lines.map((l) => `${indent} * ${l.replace(/\*\//g, "* /")}`).join("\n") +
      `\n${indent} */\n`
    );
  } catch {
    return "";
  }
}

function isReactDomAttrProperty(propSym) {
  const decls = propSym.getDeclarations();
  if (!decls || decls.length === 0) return false;
  return decls.every((d) => {
    const sf = d.getSourceFile();
    if (!sf || !isReactTypeFile(sf.fileName)) return false;
    let cur = d.parent;
    while (cur) {
      if (ts.isInterfaceDeclaration(cur) && REACT_DOM_ATTR_INTERFACES.has(cur.name.text)) {
        return true;
      }
      cur = cur.parent;
    }
    return false;
  });
}

const SPECIFIC_HTML_DOM_BASES = new Map([
  ["ButtonHTMLAttributes", "React.ButtonHTMLAttributes<HTMLButtonElement>"],
  ["InputHTMLAttributes", "React.InputHTMLAttributes<HTMLInputElement>"],
  ["AnchorHTMLAttributes", "React.AnchorHTMLAttributes<HTMLAnchorElement>"],
  ["TextareaHTMLAttributes", "React.TextareaHTMLAttributes<HTMLTextAreaElement>"],
  ["SelectHTMLAttributes", "React.SelectHTMLAttributes<HTMLSelectElement>"],
  ["FormHTMLAttributes", "React.FormHTMLAttributes<HTMLFormElement>"],
  ["LabelHTMLAttributes", "React.LabelHTMLAttributes<HTMLLabelElement>"],
  ["ImgHTMLAttributes", "React.ImgHTMLAttributes<HTMLImageElement>"],
]);

const SHARED_DOM_ATTR_INTERFACES = new Set([
  "DOMAttributes",
  "AriaAttributes",
  "Attributes",
  "ClassAttributes",
  "RefAttributes",
]);

function detectReactDomBaseFromProps(props) {
  const specificHtml = new Set();
  let sawHtml = false;
  let sawSvg = false;
  let sawSharedDom = false;
  for (const prop of props) {
    const decls = prop.getDeclarations() || [];
    for (const d of decls) {
      const sf = d.getSourceFile();
      if (!sf || !isReactTypeFile(sf.fileName)) continue;
      let cur = d.parent;
      while (cur) {
        if (ts.isInterfaceDeclaration(cur)) {
          const n = cur.name.text;
          const specific = SPECIFIC_HTML_DOM_BASES.get(n);
          if (specific) {
            specificHtml.add(specific);
          } else if (n === "SVGAttributes" || n === "SVGProps") {
            sawSvg = true;
          } else if (SHARED_DOM_ATTR_INTERFACES.has(n)) {
            sawSharedDom = true;
          } else if (REACT_DOM_ATTR_INTERFACES.has(n)) {
            sawHtml = true;
          }
        }
        cur = cur.parent;
      }
    }
  }
  if (specificHtml.size === 1) {
    return specificHtml.values().next().value;
  }
  if (specificHtml.size > 1) {
    return "React.HTMLAttributes<HTMLElement>";
  }
  if (sawSvg && !sawHtml) {
    return "React.SVGProps<SVGSVGElement>";
  }
  if (sawHtml || sawSharedDom) {
    return "React.HTMLAttributes<HTMLElement>";
  }
  return null;
}

function isStringLiteralUnion(t) {
  if (!t || !(t.flags & ts.TypeFlags.Union)) return null;
  const lits = [];
  let hasNullish = false;
  for (const arm of t.types) {
    if (arm.flags & (ts.TypeFlags.Null | ts.TypeFlags.Undefined)) {
      hasNullish = true;
    } else if (arm.isStringLiteral && arm.isStringLiteral()) {
      lits.push(arm.value);
    } else {
      return null;
    }
  }
  if (lits.length < 2) return null;
  return { lits, hasNullish };
}

function getTypeArguments(t) {
  if (!t) return null;
  if (t.aliasTypeArguments && t.aliasTypeArguments.length > 0) {
    return t.aliasTypeArguments;
  }
  if (t.typeArguments && t.typeArguments.length > 0) {
    return t.typeArguments;
  }
  if (
    checker.getTypeArguments &&
    (t.flags & ts.TypeFlags.Object) &&
    (t.objectFlags & ts.ObjectFlags.Reference)
  ) {
    const args = checker.getTypeArguments(t);
    if (args && args.length > 0) return args;
  }
  return null;
}

function isJsxElementDecl(decl) {
  const sf = decl.getSourceFile();
  if (sf && isReactTypeFile(sf.fileName)) return true;
  let cur = decl.parent;
  while (cur) {
    if (ts.isModuleDeclaration(cur) && cur.name && cur.name.text === "JSX") {
      return true;
    }
    cur = cur.parent;
  }
  return false;
}

function isReactElementType(t, depth = 0) {
  if (!t || depth > 6) return false;
  for (const sym of [t.aliasSymbol, t.getSymbol()]) {
    if (!sym) continue;
    const name = sym.getName();
    if (
      name === "ReactElement" ||
      name === "ReactNode" ||
      name === "AwaitedReactNode" ||
      name === "ReactPortal" ||
      name === "ReactFragment" ||
      name === "ReactNodeArray"
    ) {
      return true;
    }
    if (name === "Element") {
      const decls = sym.getDeclarations() || [];
      if (decls.some(isJsxElementDecl)) {
        return true;
      }
    }
    if (
      name === "Iterable" ||
      name === "Promise" ||
      name === "PromiseLike" ||
      name === "Array" ||
      name === "ReadonlyArray"
    ) {
      const typeArgs = getTypeArguments(t);
      if (typeArgs && typeArgs.length > 0 && isReactElementType(typeArgs[0], depth + 1)) {
        return true;
      }
    }
  }
  if (t.flags & ts.TypeFlags.Union) {
    let sawEl = false;
    for (const arm of t.types) {
      if (
        arm.flags &
        (ts.TypeFlags.Null |
          ts.TypeFlags.Undefined |
          ts.TypeFlags.Never |
          ts.TypeFlags.StringLike |
          ts.TypeFlags.NumberLike |
          ts.TypeFlags.BigIntLike |
          ts.TypeFlags.BooleanLike)
      ) {
        continue;
      }
      if (isReactElementType(arm, depth + 1)) {
        sawEl = true;
      } else {
        return false;
      }
    }
    return sawEl;
  }
  return false;
}

const emittedNames = new Set();
const exportedNominalTypeMap = new Map();
const localImportAliasesByTarget = new Map();
const supportQueue = [];
const queuedSymbols = new Set();
const MAX_SUPPORT_TYPES = 200;
let supportCount = 0;
let sawReactImport = false;
let sawBrokenExport = false;

function isIdentUsedInText(text, name) {
  if (!text || !name) return false;
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(?<![A-Za-z0-9_$])${escaped}(?![A-Za-z0-9_$])`).test(text);
}

function isNominalTypeSymbol(sym) {
  const target = derefAlias(sym);
  if (!target) return false;
  const flags = target.flags;
  if (
    flags &
    (ts.SymbolFlags.Interface |
      ts.SymbolFlags.Class |
      ts.SymbolFlags.RegularEnum |
      ts.SymbolFlags.ConstEnum)
  ) {
    return true;
  }
  if (flags & ts.SymbolFlags.TypeAlias) {
    const aliasDecl = (target.getDeclarations() || []).find((d) => ts.isTypeAliasDeclaration(d));
    const aliasType = checker.getDeclaredTypeOfSymbol(target);
    if (!aliasType || isErrorType(aliasType)) return false;
    if (
      isStringLiteralUnion(aliasType) &&
      (!aliasDecl || !aliasDecl.typeParameters || aliasDecl.typeParameters.length === 0)
    ) {
      return true;
    }
    const props = checker.getPropertiesOfType(aliasType);
    const isNonObjectUnion =
      aliasType.isUnion() &&
      aliasType.types.some(
        (arm) =>
          Boolean(
            arm.flags &
              (ts.TypeFlags.StringLike |
                ts.TypeFlags.NumberLike |
                ts.TypeFlags.BooleanLike |
                ts.TypeFlags.BigIntLike |
                ts.TypeFlags.ESSymbolLike |
                ts.TypeFlags.Void |
                ts.TypeFlags.Undefined |
                ts.TypeFlags.Null |
                ts.TypeFlags.Never |
                ts.TypeFlags.Any |
                ts.TypeFlags.Unknown |
                ts.TypeFlags.TypeParameter)
          ) ||
          checker.isArrayType(arm) ||
          checker.isTupleType(arm)
      );
    const isPrimOrTupleOrArrayOrFn =
      isNonObjectUnion ||
      Boolean(
        aliasType.flags &
          (ts.TypeFlags.StringLike |
            ts.TypeFlags.NumberLike |
            ts.TypeFlags.BooleanLike |
            ts.TypeFlags.BigIntLike |
            ts.TypeFlags.ESSymbolLike |
            ts.TypeFlags.Void |
            ts.TypeFlags.Undefined |
            ts.TypeFlags.Null |
            ts.TypeFlags.Never |
            ts.TypeFlags.Any |
            ts.TypeFlags.Unknown |
            ts.TypeFlags.TypeParameter)
      ) ||
      checker.isArrayType(aliasType) ||
      checker.isTupleType(aliasType) ||
      (aliasType.getCallSignatures && aliasType.getCallSignatures().length > 0);
    return !isPrimOrTupleOrArrayOrFn && props.length > 0;
  }
  return false;
}

function registerExportedNominalSymbol(exportName, sym) {
  const target = derefAlias(sym);
  if (!target || !isNominalTypeSymbol(target)) return;
  const declName =
    exportName === "default"
      ? isValidIdent(target.getName()) && target.getName() !== "default"
        ? target.getName()
        : "DefaultExport"
      : exportName;
  if (!isValidIdent(declName)) return;
  if (!exportedNominalTypeMap.has(target) || exportName === target.getName()) {
    exportedNominalTypeMap.set(target, declName);
  }
}

// Keep public names (including re-exports and extends clauses) when a selected
// signature uses a type from another export. Emit each dependency at most once.
function useExportedType(target) {
  const name = exportedNominalTypeMap.get(target);
  if (includeRoots.size && name && !emittedNames.has(name) && !queuedSymbols.has(target)) {
    queuedSymbols.add(target);
    supportQueue.push({ name, sym: target });
  }
  return name;
}

function enqueueSupportSymbol(sym, renderedText) {
  if (!sym || supportCount >= MAX_SUPPORT_TYPES) return;
  const target = derefAlias(sym);
  if (!target) return;
  const name = target.getName();
  if (!isValidIdent(name) || BUILTIN_GLOBAL_TYPES.has(name) || REACT_TYPE_NAMES.has(name)) {
    return;
  }
  if (renderedText !== undefined) {
    let used =
      isIdentUsedInText(renderedText, name) || isIdentUsedInText(renderedText, sym.getName());
    if (!used) {
      const aliases = localImportAliasesByTarget.get(target);
      if (aliases) {
        for (const aliasName of aliases) {
          if (isIdentUsedInText(renderedText, aliasName)) {
            used = true;
            break;
          }
        }
      }
    }
    if (!used) return;
  }
  if (useExportedType(target)) return;
  const decls = target.getDeclarations() || [];
  if (decls.length === 0) return;
  if (decls.every((d) => isStdLibFile(d.getSourceFile().fileName) || isReactTypeFile(d.getSourceFile().fileName))) {
    return;
  }
  if (emittedNames.has(name) || queuedSymbols.has(target)) return;
  queuedSymbols.add(target);
  supportCount++;
  supportQueue.push({ name, sym: target });
}

function collectReferencedSymbols(t, renderedText, depth, seenTypes) {
  if (!t || depth > 5 || seenTypes.has(t)) return;
  seenTypes.add(t);
  const aliasSym = t.aliasSymbol;
  if (aliasSym) {
    enqueueSupportSymbol(aliasSym, renderedText);
    for (const arg of t.aliasTypeArguments || []) {
      collectReferencedSymbols(arg, renderedText, depth + 1, seenTypes);
    }
  }
  if (t.flags & (ts.TypeFlags.Union | ts.TypeFlags.Intersection)) {
    for (const sub of t.types || []) {
      collectReferencedSymbols(sub, renderedText, depth + 1, seenTypes);
    }
    return;
  }
  if (aliasSym) return;
  const sym = t.getSymbol();
  if (sym) {
    const decls = sym.getDeclarations() || [];
    const isAnon = sym.getName() === "__type" || sym.getName() === "__object";
    if (!isAnon && decls.length > 0) {
      if (decls.some((d) => isReactTypeFile(d.getSourceFile().fileName))) {
        sawReactImport = true;
      } else if (!isStdLibFile(decls[0].getSourceFile().fileName)) {
        enqueueSupportSymbol(sym, renderedText);
      }
    }
  }
  if (t.typeArguments) {
    for (const arg of t.typeArguments) {
      collectReferencedSymbols(arg, renderedText, depth + 1, seenTypes);
    }
  }
  if (t.getCallSignatures) {
    for (const sig of t.getCallSignatures()) {
      for (const p of sig.getParameters()) {
        collectReferencedSymbols(
          checker.getTypeOfSymbolAtLocation(p, sourceFile),
          renderedText,
          depth + 1,
          seenTypes
        );
      }
      collectReferencedSymbols(sig.getReturnType(), renderedText, depth + 1, seenTypes);
    }
  }
}

function cleanTypeText(raw, typeObj) {
  // Rewrite `import("...").Foo` into `Foo` (or `React.Foo` for react imports).
  let text = raw.replace(/import\((["'])([^"']+)\1\)\./g, (_, _q, spec) => {
    const norm = spec.replace(/\\/g, "/");
    if (norm === "react" || norm.includes("/@types/react") || norm.endsWith("/react/index")) {
      sawReactImport = true;
      return "React.";
    }
    return "";
  });
  // Normalize `JSX.Element` / `React.JSX.Element`
  if (text.includes("React.") || text.includes("JSX.Element")) {
    sawReactImport = true;
  }
  if (typeObj) {
    collectReferencedSymbols(typeObj, text, 0, new Set());
  }
  return text;
}

function tryPreserveNominalTypeNode(typeNode, resolvedType, enclosingNode) {
  if (!typeNode || !resolvedType || isErrorType(resolvedType)) return null;
  if (ts.isParenthesizedTypeNode(typeNode)) {
    return tryPreserveNominalTypeNode(typeNode.type, resolvedType, enclosingNode);
  }
  if (ts.isUnionTypeNode(typeNode)) {
    const parts = [];
    for (const arm of typeNode.types) {
      if (
        arm.kind === ts.SyntaxKind.NullKeyword ||
        (ts.isLiteralTypeNode(arm) && arm.literal.kind === ts.SyntaxKind.NullKeyword)
      ) {
        parts.push("null");
      } else if (arm.kind === ts.SyntaxKind.UndefinedKeyword) {
        parts.push("undefined");
      } else {
        const armType = checker.getTypeFromTypeNode(arm);
        const preserved = tryPreserveNominalTypeNode(arm, armType, enclosingNode);
        if (!preserved) return null;
        parts.push(preserved);
      }
    }
    return parts.length > 0 ? parts.join(" | ") : null;
  }
  if (ts.isTypeReferenceNode(typeNode)) {
    const sym = checker.getSymbolAtLocation(typeNode.typeName);
    const target = derefAlias(sym);
    if (!target) return null;
    const exportedName = useExportedType(target);
    if (!exportedName) return null;
    if (typeNode.typeArguments && typeNode.typeArguments.length > 0) {
      const renderedArgs = typeNode.typeArguments.map((argNode) => {
        const argType = checker.getTypeFromTypeNode(argNode);
        return (
          tryPreserveNominalTypeNode(argNode, argType, enclosingNode) ||
          typeToCleanString(argType, argNode)
        );
      });
      return `${exportedName}<${renderedArgs.join(", ")}>`;
    }
    return exportedName;
  }
  return null;
}

function getReactTypeAndArgs(t, skipAlias) {
  if (!t) return null;
  if (!skipAlias && t.aliasSymbol) {
    const n = t.aliasSymbol.getName();
    const decls = t.aliasSymbol.getDeclarations() || [];
    if (
      (REACT_TYPE_NAMES.has(n) ||
        REACT_GENERIC_ARG_PRESERVE_NAMES.has(n) ||
        REACT_DOM_ATTR_INTERFACES.has(n)) &&
      decls.some((d) => isReactTypeFile(d.getSourceFile().fileName))
    ) {
      return { name: n, args: t.aliasTypeArguments || null };
    }
  }
  const sym = t.getSymbol();
  if (sym) {
    const n = sym.getName();
    const decls = sym.getDeclarations() || [];
    if (
      (REACT_TYPE_NAMES.has(n) ||
        REACT_GENERIC_ARG_PRESERVE_NAMES.has(n) ||
        REACT_DOM_ATTR_INTERFACES.has(n)) &&
      decls.some((d) => isReactTypeFile(d.getSourceFile().fileName))
    ) {
      let args = t.typeArguments || null;
      if (
        (!args || args.length === 0) &&
        checker.getTypeArguments &&
        (t.flags & ts.TypeFlags.Object) &&
        (t.objectFlags & ts.ObjectFlags.Reference)
      ) {
        args = checker.getTypeArguments(t);
      }
      return { name: n, args };
    }
  }
  return null;
}

function typeToCleanString(t, enclosingNode, opts = {}) {
  if (!t) return "unknown";
  if (isErrorType(t)) return "unknown";
  if (!opts.inTypeAlias && opts.typeNode) {
    const preserved = tryPreserveNominalTypeNode(opts.typeNode, t, enclosingNode);
    if (preserved) return preserved;
  }
  // Preserve exported nominal aliases & named string-literal unions by name instead of expanding inline.
  if (!opts.inTypeAlias && t.aliasSymbol && isValidIdent(t.aliasSymbol.getName())) {
    const aliasTarget = derefAlias(t.aliasSymbol);
    const exportedName = aliasTarget && useExportedType(aliasTarget);
    if (exportedName && (!t.aliasTypeArguments || t.aliasTypeArguments.length === 0)) {
      return exportedName;
    }
    const n = t.aliasSymbol.getName();
    if (!t.aliasTypeArguments || t.aliasTypeArguments.length === 0) {
      const litUnion = isStringLiteralUnion(t);
      if (litUnion) {
        enqueueSupportSymbol(t.aliasSymbol, n);
        return n;
      }
    }
  }
  // Preserve `React.CSSProperties`, `React.ReactNode`, `React.ReactElement`, `React.Ref`,
  // `React.ForwardRefExoticComponent<P>`, `React.MemoExoticComponent<T>`, etc.
  const depth = opts._depth || 0;
  const reactMatch = getReactTypeAndArgs(t, Boolean(opts.inTypeAlias));
  if (reactMatch) {
    sawReactImport = true;
    const { name: n, args } = reactMatch;
    const preserveArgs =
      REACT_GENERIC_ARG_PRESERVE_NAMES.has(n) || REACT_DOM_ATTR_INTERFACES.has(n);
    if (preserveArgs && args && args.length > 0 && depth < 8) {
      const renderedArgs = args
        .map((a) => typeToCleanString(a, enclosingNode, { _depth: depth + 1 }))
        .join(", ");
      return `React.${n}<${renderedArgs}>`;
    }
    return `React.${n}`;
  }
  const flags = opts.inTypeAlias ? ALIAS_RHS_FORMAT_FLAGS : REF_FORMAT_FLAGS;
  const raw = checker.typeToString(t, enclosingNode || sourceFile, flags);
  return cleanTypeText(raw, t);
}

function formatTypeParams(typeParamDecls) {
  if (!typeParamDecls || typeParamDecls.length === 0) return "";
  const parts = typeParamDecls.map((tp) => {
    let s = tp.name.text;
    if (tp.constraint) {
      const ct = checker.getTypeFromTypeNode(tp.constraint);
      if (!isErrorType(ct)) {
        s += ` extends ${typeToCleanString(ct, tp)}`;
      }
    }
    if (tp.default) {
      const dt = checker.getTypeFromTypeNode(tp.default);
      if (!isErrorType(dt)) {
        s += ` = ${typeToCleanString(dt, tp)}`;
      }
    }
    return s;
  });
  return `<${parts.join(", ")}>`;
}

function formatSignatureParams(sig, enclosingNode) {
  const params = sig.getParameters();
  const decl = sig.getDeclaration();
  const declParams = decl && decl.parameters ? decl.parameters : [];
  const out = [];
  for (let i = 0; i < params.length; i++) {
    const p = params[i];
    const pDecl = declParams[i];
    const isRest = Boolean(pDecl && pDecl.dotDotDotToken);
    const isOpt = Boolean((p.flags & ts.SymbolFlags.Optional) || (pDecl && pDecl.questionToken));
    const pType = checker.getTypeOfSymbolAtLocation(p, pDecl || enclosingNode || sourceFile);
    let tyStr = typeToCleanString(pType, pDecl || enclosingNode, {
      typeNode: pDecl && pDecl.type ? pDecl.type : undefined,
    });
    const pName = p.getName();
    const safeName = isValidIdent(pName) ? pName : `arg${i}`;
    out.push(`${isRest ? "..." : ""}${safeName}${!isRest && isOpt ? "?" : ""}: ${tyStr}`);
  }
  return out.join(", ");
}

function emitPropsTypeInline(propsType, enclosingNode) {
  if (!propsType || isErrorType(propsType)) return "{}";
  let effectiveType = propsType;
  if (checker.getNonNullableType) {
    const nonNull = checker.getNonNullableType(propsType);
    if (nonNull && !(nonNull.flags & ts.TypeFlags.Never)) {
      effectiveType = nonNull;
    }
  }
  const PRIMITIVE_FLAGS =
    ts.TypeFlags.StringLike |
    ts.TypeFlags.NumberLike |
    ts.TypeFlags.BooleanLike |
    ts.TypeFlags.BigIntLike |
    ts.TypeFlags.ESSymbolLike |
    ts.TypeFlags.Void |
    ts.TypeFlags.Undefined |
    ts.TypeFlags.Null |
    ts.TypeFlags.Never |
    ts.TypeFlags.Any |
    ts.TypeFlags.Unknown;
  if (effectiveType.flags & PRIMITIVE_FLAGS) {
    return typeToCleanString(propsType, enclosingNode);
  }
  const props = checker.getPropertiesOfType(effectiveType);
  if (!props || props.length === 0) {
    return typeToCleanString(propsType, enclosingNode);
  }
  const domBase = detectReactDomBaseFromProps(props);
  const ownLines = [];
  for (const prop of props) {
    const propName = prop.getName();
    if (propName === "key") continue;
    if (domBase && isReactDomAttrProperty(prop)) continue;
    const isOpt = Boolean(prop.flags & ts.SymbolFlags.Optional);
    const decl = (prop.getDeclarations() || [])[0];
    const propType = checker.getTypeOfSymbolAtLocation(prop, decl || enclosingNode || sourceFile);
    if (isErrorType(propType)) {
      const typeText =
        decl?.type &&
        decl.type.pos >= 0 &&
        typeof decl.getSourceFile === "function" &&
        decl.getSourceFile()
          ? decl.type.getText()
          : "unknown type";
      console.error(`Could not resolve React prop ${propName} (${typeText}).`);
      sawBrokenExport = true;
      continue;
    }
    const tyStr = typeToCleanString(propType, decl || enclosingNode);
    ownLines.push(`${formatPropName(propName)}${isOpt ? "?" : ""}: ${tyStr}`);
  }
  const ownObj = ownLines.length > 0 ? `{ ${ownLines.join("; ")} }` : null;
  if (domBase && ownObj) {
    sawReactImport = true;
    return `${domBase} & ${ownObj}`;
  }
  if (domBase) {
    sawReactImport = true;
    return domBase;
  }
  return ownObj || "{}";
}

function nextMemberFilter(memberFilter, childName) {
  if (!memberFilter) return { matched: true, childFilter: null };
  if (memberFilter.has(childName)) return { matched: true, childFilter: null };
  const prefix = `${childName}.`;
  let nested = null;
  for (const entry of memberFilter) {
    if (entry.startsWith(prefix)) {
      if (!nested) nested = new Set();
      nested.add(entry.slice(prefix.length));
    }
  }
  return nested ? { matched: true, childFilter: nested } : { matched: false, childFilter: null };
}

function extractReactComponentCall(t) {
  if (!t || isErrorType(t)) return null;
  const sigs = t.getCallSignatures ? t.getCallSignatures() : [];
  const reactSigs = sigs.filter((sig) => {
    const ret = sig.getReturnType();
    if (!isReactElementType(ret)) return false;
    const nonThis = sig.getParameters().filter((p) => p.getName() !== "this");
    return nonThis.length <= 1;
  });
  if (reactSigs.length === 0) return null;
  return reactSigs;
}

function inspectReactComponentType(t, enclosingNode, depth = 0, memberFilter = null) {
  if (!t || depth > 5) return null;
  const reactSigs = memberFilter ? null : extractReactComponentCall(t);
  const props = t.getProperties ? t.getProperties() : [];
  const subParts = [];
  for (const prop of props) {
    const name = prop.getName();
    if (!isValidIdent(name)) continue;
    const isPascal = /^[A-Z]/.test(name);
    if (!isPascal && !KNOWN_HTML_TAGS.has(name)) continue;
    const step = nextMemberFilter(memberFilter, name);
    if (!step.matched) continue;
    const decl = (prop.getDeclarations() || [])[0];
    const subType = checker.getTypeOfSymbolAtLocation(prop, decl || enclosingNode || sourceFile);
    const subExpr = emitReactComponentTypeExpr(
      subType,
      decl || enclosingNode,
      depth + 1,
      step.childFilter
    );
    if (subExpr) {
      subParts.push(`${name}: ${subExpr}`);
    }
  }
  if (!reactSigs && subParts.length === 0) return null;

  sawReactImport = true;
  let primaryExpr = null;
  if (reactSigs) {
    // Merge overloads or emit generic function signature cleanly.
    if (reactSigs.length === 1) {
      const sig = reactSigs[0];
      const decl = sig.getDeclaration();
      const tps = decl && decl.typeParameters ? formatTypeParams(decl.typeParameters) : "";
      const nonThis = sig.getParameters().filter((p) => p.getName() !== "this");
      if (nonThis.length === 0) {
        primaryExpr = tps ? `(${tps}() => React.JSX.Element)` : "React.FC<{}>";
      } else {
        const pSym = nonThis[0];
        const pDecl = (pSym.getDeclarations() || [])[0];
        const pType = checker.getTypeOfSymbolAtLocation(pSym, pDecl || decl || enclosingNode || sourceFile);
        const propsExpr = emitPropsTypeInline(pType, pDecl || decl || enclosingNode);
        primaryExpr = tps
          ? `(${tps}(props: ${propsExpr}) => React.JSX.Element)`
          : `React.FC<${propsExpr}>`;
      }
    } else {
      const overloadExprs = reactSigs.map((sig) => {
        const decl = sig.getDeclaration();
        const tps = decl && decl.typeParameters ? formatTypeParams(decl.typeParameters) : "";
        const nonThis = sig.getParameters().filter((p) => p.getName() !== "this");
        if (nonThis.length === 0) return `(${tps}() => React.JSX.Element)`;
        const pSym = nonThis[0];
        const pDecl = (pSym.getDeclarations() || [])[0];
        const pType = checker.getTypeOfSymbolAtLocation(pSym, pDecl || decl || enclosingNode || sourceFile);
        const propsExpr = emitPropsTypeInline(pType, pDecl || decl || enclosingNode);
        return `(${tps}(props: ${propsExpr}) => React.JSX.Element)`;
      });
      primaryExpr = overloadExprs.join(" & ");
    }
  }

  let expr;
  if (primaryExpr && subParts.length > 0) {
    expr = `${primaryExpr} & { ${subParts.join("; ")} }`;
  } else if (primaryExpr) {
    expr = primaryExpr;
  } else {
    expr = `{ ${subParts.join("; ")} }`;
  }
  return { reactSigs, subParts, expr };
}

function emitReactComponentTypeExpr(t, enclosingNode, depth = 0, memberFilter = null) {
  const inspected = inspectReactComponentType(t, enclosingNode, depth, memberFilter);
  return inspected ? inspected.expr : null;
}

function emitInterfaceFromType(out, exportKw, name, typeParamDecls, typeObj, doc, indent, ifaceDecl) {
  const props = checker.getPropertiesOfType(typeObj);
  const domBase = reactFlag ? detectReactDomBaseFromProps(props) : null;
  const tps = formatTypeParams(typeParamDecls);
  const preservedBases = [];
  const preservedBasePropNames = new Set();
  if (ifaceDecl && ifaceDecl.heritageClauses) {
    for (const hc of ifaceDecl.heritageClauses) {
      if (hc.token !== ts.SyntaxKind.ExtendsKeyword) continue;
      for (const expr of hc.types) {
        const baseType = checker.getTypeAtLocation(expr);
        const baseSym = baseType && baseType.getSymbol ? derefAlias(baseType.getSymbol()) : null;
        const baseName = baseSym && useExportedType(baseSym);
        if (!baseName || baseName === name) continue;
        preservedBases.push(typeToCleanString(baseType, expr));
        for (const bp of checker.getPropertiesOfType(baseType)) {
          preservedBasePropNames.add(bp.getName());
        }
      }
    }
  }
  const allBases = [...preservedBases];
  if (domBase) {
    allBases.push(domBase);
    sawReactImport = true;
  }
  const extClause = allBases.length > 0 ? ` extends ${allBases.join(", ")}` : "";

  out.push(`${doc}${indent}${exportKw}interface ${name}${tps}${extClause} {\n`);
  for (const prop of props) {
    const propName = prop.getName();
    if (domBase && isReactDomAttrProperty(prop)) continue;
    const decl = (prop.getDeclarations() || [])[0];
    if (
      preservedBasePropNames.has(propName) &&
      (!decl || !ifaceDecl || decl.parent !== ifaceDecl)
    ) {
      continue;
    }
    const isOpt = Boolean(prop.flags & ts.SymbolFlags.Optional);
    const isReadonly = Boolean(
      decl &&
        decl.modifiers &&
        decl.modifiers.some((m) => m.kind === ts.SyntaxKind.ReadonlyKeyword)
    );
    const propType = checker.getTypeOfSymbolAtLocation(prop, decl || sourceFile);
    const tyStr = typeToCleanString(propType, decl || sourceFile, {
      typeNode: decl && decl.type ? decl.type : undefined,
    });
    const propDoc = formatDocComment(prop, `${indent}    `);
    out.push(
      `${propDoc}${indent}    ${isReadonly ? "readonly " : ""}${formatPropName(propName)}${isOpt ? "?" : ""}: ${tyStr};\n`
    );
  }
  // Emit index signatures (string/number)
  const strIdx = checker.getIndexTypeOfType(typeObj, ts.IndexKind.String);
  if (strIdx && !isErrorType(strIdx)) {
    out.push(`${indent}    [key: string]: ${typeToCleanString(strIdx, sourceFile)};\n`);
  }
  const numIdx = checker.getIndexTypeOfType(typeObj, ts.IndexKind.Number);
  if (numIdx && !isErrorType(numIdx)) {
    out.push(`${indent}    [index: number]: ${typeToCleanString(numIdx, sourceFile)};\n`);
  }
  out.push(`${indent}}\n\n`);
}

function emitClassDecl(out, exportKw, exportName, sym, isExported, indent) {
  const decl = (sym.getDeclarations() || []).find((d) => ts.isClassDeclaration(d));
  if (!decl) return false;
  const doc = formatDocComment(sym, indent);
  const tps = formatTypeParams(decl.typeParameters);
  let extClause = "";
  if (decl.heritageClauses) {
    for (const hc of decl.heritageClauses) {
      if (hc.token === ts.SyntaxKind.ExtendsKeyword && hc.types.length > 0) {
        const baseNode = hc.types[0];
        const baseType = checker.getTypeAtLocation(baseNode);
        if (!isErrorType(baseType)) {
          extClause = ` extends ${typeToCleanString(baseType, baseNode)}`;
        }
      }
    }
  }
  const isAbstract = Boolean(
    decl.modifiers && decl.modifiers.some((m) => m.kind === ts.SyntaxKind.AbstractKeyword)
  );
  out.push(
    `${doc}${indent}${exportKw}declare ${isAbstract ? "abstract " : ""}class ${exportName}${tps}${extClause} {\n`
  );
  const ctorType = checker.getTypeOfSymbolAtLocation(sym, decl);
  // Only emit constructors & static members on classes exported from the entry module;
  // internal supporting handle classes must not expose unexported JS constructors/statics.
  if (isExported) {
    for (const csig of ctorType.getConstructSignatures()) {
      out.push(`${indent}    constructor(${formatSignatureParams(csig, decl)});\n`);
    }
  }
  const instType = checker.getDeclaredTypeOfSymbol(sym);
  for (const prop of checker.getPropertiesOfType(instType)) {
    const pDecls = prop.getDeclarations() || [];
    // Only emit members declared on this class (inherited members come from `extends`).
    if (extClause && !pDecls.some((d) => d.parent === decl)) continue;
    const pName = prop.getName();
    if (!isValidIdent(pName)) continue;
    const pDecl = pDecls[0];
    const isPrivate = Boolean(
      pDecl &&
        pDecl.modifiers &&
        pDecl.modifiers.some(
          (m) => m.kind === ts.SyntaxKind.PrivateKeyword || m.kind === ts.SyntaxKind.ProtectedKeyword
        )
    );
    if (isPrivate) continue;
    const pType = checker.getTypeOfSymbolAtLocation(prop, pDecl || decl);
    const sigs = pType.getCallSignatures();
    if (sigs.length > 0 && pDecl && ts.isMethodDeclaration(pDecl)) {
      for (const sig of sigs) {
        const sDecl = sig.getDeclaration();
        const mTps = sDecl && sDecl.typeParameters ? formatTypeParams(sDecl.typeParameters) : "";
        const ret = typeToCleanString(sig.getReturnType(), sDecl || decl, {
          typeNode: sDecl && sDecl.type ? sDecl.type : undefined,
        });
        out.push(`${indent}    ${pName}${mTps}(${formatSignatureParams(sig, sDecl || decl)}): ${ret};\n`);
      }
    } else {
      const isOpt = Boolean(prop.flags & ts.SymbolFlags.Optional);
      const isRo = Boolean(
        pDecl &&
          pDecl.modifiers &&
          pDecl.modifiers.some((m) => m.kind === ts.SyntaxKind.ReadonlyKeyword)
      );
      out.push(
        `${indent}    ${isRo ? "readonly " : ""}${pName}${isOpt ? "?" : ""}: ${typeToCleanString(pType, pDecl || decl, {
          typeNode: pDecl && pDecl.type ? pDecl.type : undefined,
        })};\n`
      );
    }
  }
  if (isExported) {
    for (const prop of checker.getPropertiesOfType(ctorType)) {
      const pName = prop.getName();
      if (pName === "prototype" || !isValidIdent(pName)) continue;
      const pDecls = prop.getDeclarations() || [];
      if (!pDecls.some((d) => d.parent === decl)) continue;
      const pDecl = pDecls[0];
      const pType = checker.getTypeOfSymbolAtLocation(prop, pDecl || decl);
      const sigs = pType.getCallSignatures();
      if (sigs.length > 0) {
        for (const sig of sigs) {
          const sDecl = sig.getDeclaration();
          const mTps = sDecl && sDecl.typeParameters ? formatTypeParams(sDecl.typeParameters) : "";
          const ret = typeToCleanString(sig.getReturnType(), sDecl || decl, {
          typeNode: sDecl && sDecl.type ? sDecl.type : undefined,
        });
          out.push(
            `${indent}    static ${pName}${mTps}(${formatSignatureParams(sig, sDecl || decl)}): ${ret};\n`
          );
        }
      } else {
        out.push(`${indent}    static ${pName}: ${typeToCleanString(pType, pDecl || decl)};\n`);
      }
    }
  }
  out.push(`${indent}}\n\n`);
  return true;
}

function emitSymbol(
  out,
  exportName,
  sym,
  isExported,
  indent = "",
  memberFilter = null,
  scopePrefix = ""
) {
  const target = derefAlias(sym);
  if (!target) return;
  const decls = target.getDeclarations() || [];
  const isDefault = exportName === "default";
  const declIdent = decls.find((d) => d.name && ts.isIdentifier(d.name))?.name.text;
  const declName = isDefault
    ? isValidIdent(target.getName()) && target.getName() !== "default"
      ? target.getName()
      : declIdent && isValidIdent(declIdent)
        ? declIdent
        : "DefaultExport"
    : exportName;
  if (!isValidIdent(declName)) return;
  const emitKey = scopePrefix ? `${scopePrefix}.${declName}` : declName;
  if (emittedNames.has(emitKey) && !isDefault) return;
  emittedNames.add(emitKey);

  const exportKw = isExported ? (isDefault ? "" : "export ") : "";
  const doc = formatDocComment(target, indent);
  const flags = target.flags;

  // Enum
  if (flags & (ts.SymbolFlags.RegularEnum | ts.SymbolFlags.ConstEnum)) {
    const enumDecl = decls.find((d) => ts.isEnumDeclaration(d));
    if (enumDecl) {
      const isConst = Boolean(flags & ts.SymbolFlags.ConstEnum);
      out.push(`${doc}${indent}${exportKw}declare ${isConst ? "const " : ""}enum ${declName} {\n`);
      for (const member of enumDecl.members) {
        const mName = member.name.getText();
        const val = checker.getConstantValue(member);
        if (typeof val === "string") {
          out.push(`${indent}    ${mName} = ${JSON.stringify(val)},\n`);
        } else if (typeof val === "number") {
          out.push(`${indent}    ${mName} = ${val},\n`);
        } else {
          out.push(`${indent}    ${mName},\n`);
        }
      }
      out.push(`${indent}}\n\n`);
      if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
      return;
    }
  }

  // Class
  if (flags & ts.SymbolFlags.Class) {
    if (emitClassDecl(out, exportKw, declName, target, isExported, indent)) {
      if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
      return;
    }
  }

  // Function (including function-declared React components with expanded props / compound members)
  if (flags & ts.SymbolFlags.Function) {
    const fnType = checker.getTypeOfSymbolAtLocation(target, decls[0] || sourceFile);
    if (isErrorType(fnType)) {
      console.error(`Could not resolve type of function ${declName}.`);
      sawBrokenExport = true;
      return;
    }
    if (reactFlag && (/^[A-Z]/.test(declName) || isDefault)) {
      const inspected = inspectReactComponentType(
        fnType,
        decls[0] || sourceFile,
        0,
        memberFilter
      );
      if (memberFilter) {
        if (inspected && inspected.subParts.length > 0) {
          out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${inspected.expr};\n\n`);
          if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
        }
        return;
      }
      if (inspected) {
        if (inspected.subParts.length > 0) {
          out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${inspected.expr};\n\n`);
          if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
          return;
        }
        if (inspected.reactSigs && inspected.reactSigs.length > 0) {
          for (const sig of inspected.reactSigs) {
            const sDecl = sig.getDeclaration();
            const tps =
              sDecl && sDecl.typeParameters ? formatTypeParams(sDecl.typeParameters) : "";
            const nonThis = sig.getParameters().filter((p) => p.getName() !== "this");
            let paramsStr = "";
            if (nonThis.length === 1) {
              const pSym = nonThis[0];
              const pDecl = (pSym.getDeclarations() || [])[0];
              const pType = checker.getTypeOfSymbolAtLocation(
                pSym,
                pDecl || sDecl || decls[0] || sourceFile
              );
              const propsExpr = emitPropsTypeInline(
                pType,
                pDecl || sDecl || decls[0] || sourceFile
              );
              paramsStr = `props: ${propsExpr}`;
            }
            out.push(
              `${doc}${indent}${exportKw}declare function ${declName}${tps}(${paramsStr}): React.JSX.Element;\n`
            );
          }
          out.push("\n");
          if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
          return;
        }
      }
    }
    if (memberFilter) {
      return;
    }
    const sigs = fnType.getCallSignatures();
    for (const sig of sigs) {
      const sDecl = sig.getDeclaration();
      const tps = sDecl && sDecl.typeParameters ? formatTypeParams(sDecl.typeParameters) : "";
      const params = formatSignatureParams(sig, sDecl || sourceFile);
      const retType = sig.getReturnType();
      if (isErrorType(retType)) {
        console.error(`Could not resolve return type of function ${declName}.`);
        sawBrokenExport = true;
        return;
      }
      const ret = typeToCleanString(retType, sDecl || sourceFile, {
        typeNode: sDecl && sDecl.type ? sDecl.type : undefined,
      });
      out.push(`${doc}${indent}${exportKw}declare function ${declName}${tps}(${params}): ${ret};\n`);
    }
    out.push("\n");
    if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
    return;
  }

  // Variable / Constant (including React FC / ForwardRef / Compound / OverridableComponent)
  if (flags & (ts.SymbolFlags.Variable | ts.SymbolFlags.BlockScopedVariable)) {
    const varType = checker.getTypeOfSymbolAtLocation(target, decls[0] || sourceFile);
    if (isErrorType(varType)) {
      console.error(`Could not resolve type of variable ${declName}.`);
      sawBrokenExport = true;
      return;
    }
    if (reactFlag) {
      const reactExpr = emitReactComponentTypeExpr(
        varType,
        decls[0] || sourceFile,
        0,
        memberFilter
      );
      if (reactExpr) {
        out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${reactExpr};\n\n`);
        if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
        return;
      }
    }
    if (memberFilter) {
      return;
    }
    const tyStr = typeToCleanString(varType, decls[0] || sourceFile);
    out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${tyStr};\n\n`);
    if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
    return;
  }

  // Interface
  if (flags & ts.SymbolFlags.Interface) {
    const ifaceDecl = decls.find((d) => ts.isInterfaceDeclaration(d));
    const ifaceType = checker.getDeclaredTypeOfSymbol(target);
    if (isErrorType(ifaceType)) {
      sawBrokenExport = true;
      return;
    }
    const callSigs = ifaceType.getCallSignatures();
    const props = checker.getPropertiesOfType(ifaceType);
    if (callSigs.length > 0 && props.length === 0) {
      const sig = callSigs[0];
      const sDecl = sig.getDeclaration();
      const tps = ifaceDecl && ifaceDecl.typeParameters ? formatTypeParams(ifaceDecl.typeParameters) : "";
      const ret = typeToCleanString(sig.getReturnType(), sDecl || ifaceDecl || sourceFile);
      out.push(
        `${doc}${indent}${exportKw}type ${declName}${tps} = (${formatSignatureParams(sig, sDecl || ifaceDecl || sourceFile)}) => ${ret};\n\n`
      );
      return;
    }
    emitInterfaceFromType(
      out,
      exportKw,
      declName,
      ifaceDecl ? ifaceDecl.typeParameters : undefined,
      ifaceType,
      doc,
      indent,
      ifaceDecl
    );
    return;
  }

  // Type Alias (expands Omit/Pick/Partial/Required/infer/conditional/mapped/discriminated unions!)
  if (flags & ts.SymbolFlags.TypeAlias) {
    const aliasDecl = decls.find((d) => ts.isTypeAliasDeclaration(d));
    const aliasType = checker.getDeclaredTypeOfSymbol(target);
    if (isErrorType(aliasType)) {
      sawBrokenExport = true;
      return;
    }
    const tps = aliasDecl && aliasDecl.typeParameters ? formatTypeParams(aliasDecl.typeParameters) : "";

    // Keep string-literal unions as `export type Name = "a" | "b";` for typed Rust enums.
    const strUnion = isStringLiteralUnion(aliasType);
    if (strUnion && (!aliasDecl || !aliasDecl.typeParameters || aliasDecl.typeParameters.length === 0)) {
      const parts = strUnion.lits.map((s) => JSON.stringify(s));
      if (strUnion.hasNullish) parts.push("null");
      out.push(`${doc}${indent}${exportKw}type ${declName} = ${parts.join(" | ")};\n\n`);
      return;
    }

    // Flatten concrete object/utility/intersection/mapped/discriminated-union aliases into interfaces!
    const props = checker.getPropertiesOfType(aliasType);
    const isNonObjectUnion =
      aliasType.isUnion() &&
      aliasType.types.some(
        (arm) =>
          Boolean(
            arm.flags &
              (ts.TypeFlags.StringLike |
                ts.TypeFlags.NumberLike |
                ts.TypeFlags.BooleanLike |
                ts.TypeFlags.BigIntLike |
                ts.TypeFlags.ESSymbolLike |
                ts.TypeFlags.Void |
                ts.TypeFlags.Undefined |
                ts.TypeFlags.Null |
                ts.TypeFlags.Never |
                ts.TypeFlags.Any |
                ts.TypeFlags.Unknown |
                ts.TypeFlags.TypeParameter)
          ) ||
          checker.isArrayType(arm) ||
          checker.isTupleType(arm)
      );
    const isPrimOrTupleOrArrayOrFn =
      isNonObjectUnion ||
      Boolean(
        aliasType.flags &
          (ts.TypeFlags.StringLike |
            ts.TypeFlags.NumberLike |
            ts.TypeFlags.BooleanLike |
            ts.TypeFlags.BigIntLike |
            ts.TypeFlags.ESSymbolLike |
            ts.TypeFlags.Void |
            ts.TypeFlags.Undefined |
            ts.TypeFlags.Null |
            ts.TypeFlags.Never |
            ts.TypeFlags.Any |
            ts.TypeFlags.Unknown |
            ts.TypeFlags.TypeParameter)
      ) ||
      checker.isArrayType(aliasType) ||
      checker.isTupleType(aliasType) ||
      (aliasType.getCallSignatures && aliasType.getCallSignatures().length > 0);

    if (!isPrimOrTupleOrArrayOrFn && props.length > 0) {
      emitInterfaceFromType(
        out,
        exportKw,
        declName,
        aliasDecl ? aliasDecl.typeParameters : undefined,
        aliasType,
        doc,
        indent
      );
      return;
    }

    const tyStr = typeToCleanString(aliasType, aliasDecl || sourceFile, { inTypeAlias: true });
    out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = ${tyStr};\n\n`);
    return;
  }

  // Namespace
  if (flags & (ts.SymbolFlags.NamespaceModule | ts.SymbolFlags.ValueModule)) {
    const nsExports = checker.getExportsOfModule(target);
    if (nsExports && nsExports.length > 0) {
      const childScope = scopePrefix ? `${scopePrefix}.${declName}` : declName;
      const nsBody = [];
      if (memberFilter) {
        const emittedChildren = new Set();
        for (const child of nsExports) {
          const step = nextMemberFilter(memberFilter, child.getName());
          if (!step.matched) continue;
          emittedChildren.add(child.getName());
          emitSymbol(
            nsBody,
            child.getName(),
            child,
            true,
            `${indent}    `,
            step.childFilter,
            childScope
          );
        }
        // Pull in any sibling types/interfaces/enums/namespaces inside the same namespace
        // referenced by the emitted members so qualified `Ns.Type` references remain self-contained.
        let addedSibling = true;
        while (addedSibling && nsBody.length > 0) {
          addedSibling = false;
          const text = nsBody.join("");
          for (const child of nsExports) {
            const cName = child.getName();
            if (emittedChildren.has(cName)) continue;
            const cTarget = derefAlias(child);
            const isTypeOrNs = Boolean(
              cTarget &&
                (cTarget.flags &
                  (ts.SymbolFlags.Interface |
                    ts.SymbolFlags.TypeAlias |
                    ts.SymbolFlags.Class |
                    ts.SymbolFlags.RegularEnum |
                    ts.SymbolFlags.ConstEnum |
                    ts.SymbolFlags.NamespaceModule |
                    ts.SymbolFlags.ValueModule))
            );
            if (!isTypeOrNs) continue;
            if (isIdentUsedInText(text, cName)) {
              emittedChildren.add(cName);
              emitSymbol(nsBody, cName, child, true, `${indent}    `, null, childScope);
              addedSibling = true;
            }
          }
        }
      } else {
        for (const child of nsExports) {
          emitSymbol(nsBody, child.getName(), child, true, `${indent}    `, null, childScope);
        }
      }
      if (nsBody.length > 0) {
        out.push(`${doc}${indent}${exportKw}declare namespace ${declName} {\n`);
        out.push(...nsBody);
        out.push(`${indent}}\n\n`);
        if (isDefault) out.push(`${indent}export default ${declName};\n\n`);
      }
    }
  }
}

// Record local aliased type imports (`import { RenamedHelper as LocalHelper }`) upfront
// so rendered references using `LocalHelper` enqueue the underlying `RenamedHelper` symbol.
for (const stmt of sourceFile.statements) {
  if (!ts.isImportDeclaration(stmt) || !stmt.importClause || !stmt.importClause.namedBindings) {
    continue;
  }
  const nb = stmt.importClause.namedBindings;
  if (!ts.isNamedImports(nb)) continue;
  for (const elem of nb.elements) {
    if (!elem.propertyName) continue;
    const localSym = checker.getSymbolAtLocation(elem.name);
    const targetSym = derefAlias(localSym);
    if (!targetSym) continue;
    let set = localImportAliasesByTarget.get(targetSym);
    if (!set) {
      set = new Set();
      localImportAliasesByTarget.set(targetSym, set);
    }
    set.add(elem.name.text);
  }
}

// Collect all exported declarations (entry + triple-slash references) and pre-register
// nominal exported type names so signatures preserve `PublicConfig` instead of expanding inline.
const referencedExports = [];
if (sourceFile.referencedFiles && sourceFile.referencedFiles.length > 0) {
  const baseDir = path.dirname(entryPath);
  for (const ref of sourceFile.referencedFiles) {
    const refPath = path.resolve(baseDir, ref.fileName);
    const refSf = program.getSourceFile(refPath);
    if (!refSf) continue;
    const refModSym = checker.getSymbolAtLocation(refSf);
    if (!refModSym) continue;
    for (const exp of checker.getExportsOfModule(refModSym)) {
      referencedExports.push(exp);
    }
  }
}

// Resolve the selected surface first. The support queue below retains referenced
// types without expanding unrelated exports or reporting their diagnostics.
// Supports both whole root names (`AnimatePresence`, `default`) and dotted member selectors
// (`motion.div`, `Dialog.Root`, `Form.Field.Label`, `default.Item`) so compound bundles like
// `motion` skip expanding unrequested members.
const rawInclude = process.argv.slice(4);
const includeRoots = new Map();
for (const entry of rawInclude) {
  const dot = entry.indexOf(".");
  if (dot === -1) {
    includeRoots.set(entry, null);
  } else {
    const root = entry.slice(0, dot);
    const tail = entry.slice(dot + 1);
    if (!root || !tail) continue;
    if (!includeRoots.has(root)) {
      includeRoots.set(root, new Set([tail]));
    } else {
      const existing = includeRoots.get(root);
      if (existing !== null) {
        existing.add(tail);
      }
    }
  }
}

function memberFilterForExport(exp) {
  if (!includeRoots.size) return { selected: true, memberFilter: null };
  const expName = exp.getName();
  const keys = [expName];
  if (expName === "default") {
    const target = derefAlias(exp);
    if (target) {
      keys.push(target.getName());
      for (const d of target.getDeclarations() || []) {
        if (d.name && ts.isIdentifier(d.name)) {
          keys.push(d.name.text);
        }
      }
    }
  }
  let matched = false;
  let combined = null;
  for (const key of keys) {
    if (!includeRoots.has(key)) continue;
    matched = true;
    const entry = includeRoots.get(key);
    if (entry === null) {
      return { selected: true, memberFilter: null };
    }
    if (!combined) combined = new Set();
    for (const tail of entry) {
      combined.add(tail);
    }
  }
  return { selected: matched, memberFilter: combined };
}

const exportsToResolve = [...rawExports, ...referencedExports];
const deferredNamespaces = [];
const selected = [];
for (const exp of exportsToResolve) {
  const res = memberFilterForExport(exp);
  if (res.selected) {
    selected.push({ exp, memberFilter: res.memberFilter });
    continue;
  }
  const target = derefAlias(exp);
  if (target?.flags & (ts.SymbolFlags.NamespaceModule | ts.SymbolFlags.ValueModule)) {
    deferredNamespaces.push(exp);
  }
}
for (const exp of exportsToResolve) {
  registerExportedNominalSymbol(exp.getName(), exp);
}

const bodyChunks = [];
for (const { exp, memberFilter } of selected) {
  emitSymbol(bodyChunks, exp.getName(), exp, true, "", memberFilter);
}

// Drain queued supporting types referenced from sibling files / node_modules, and pull in
// any unrequested namespaces only when actually referenced (e.g. `API.Row`) so unrelated
// broken namespaces do not fail `--include`.
const supportChunks = [];
const drainSupportQueue = () => {
  while (supportQueue.length > 0) {
    const next = supportQueue.shift();
    if (!emittedNames.has(next.name)) {
      emitSymbol(supportChunks, next.name, next.sym, false, "");
    }
  }
};
drainSupportQueue();
if (deferredNamespaces.length > 0) {
  const emittedNamespaces = new Set();
  let addedNamespace = true;
  while (addedNamespace) {
    addedNamespace = false;
    const emittedText = bodyChunks.join("") + supportChunks.join("");
    for (const nsExp of deferredNamespaces) {
      const nsName = nsExp.getName();
      if (emittedNamespaces.has(nsName) || emittedNames.has(nsName)) continue;
      const escaped = nsName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      if (new RegExp(`\\b${escaped}\\b`).test(emittedText)) {
        emittedNamespaces.add(nsName);
        emitSymbol(bodyChunks, nsName, nsExp, true, "");
        drainSupportQueue();
        addedNamespace = true;
      }
    }
  }
}

// Preserve local aliased type imports (`import { RenamedHelper as LocalHelper } from "./helpers"`)
// when the original symbol was emitted so references using the local alias stay typed.
for (const stmt of sourceFile.statements) {
  if (!ts.isImportDeclaration(stmt) || !stmt.importClause || !stmt.importClause.namedBindings) {
    continue;
  }
  const nb = stmt.importClause.namedBindings;
  if (!ts.isNamedImports(nb)) continue;
  for (const elem of nb.elements) {
    if (!elem.propertyName) continue;
    const origName = elem.propertyName.text;
    const localName = elem.name.text;
    if (origName !== localName && emittedNames.has(origName) && !emittedNames.has(localName)) {
      emittedNames.add(localName);
      supportChunks.push(`type ${localName} = ${origName};\n\n`);
    }
  }
}

if (sawBrokenExport) {
  process.exit(2);
}
if (bodyChunks.length === 0 && supportChunks.length === 0) {
  if (rawInclude.length > 0) {
    console.error(
      `None of the requested --include target(s) (${rawInclude.join(", ")}) matched exports of "${entryPath}".`
    );
  } else {
    console.error(`No exportable declarations found in "${entryPath}".`);
  }
  process.exit(2);
}

let output = "";
if (sawReactImport) {
  output += 'import * as React from "react";\n\n';
}
output += supportChunks.join("") + bodyChunks.join("");
process.stdout.write(output);
