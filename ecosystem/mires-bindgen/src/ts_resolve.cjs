"use strict";

const fs = require("fs");
const path = require("path");
const Module = require("module");

const entryArg = process.argv[2];
const reactFlag = process.argv[3] === "1";
let useMiresWeb = false;
const rawInclude = [];
for (const arg of process.argv.slice(4)) {
  if (arg === "--use-mires-web") {
    useMiresWeb = true;
  } else {
    rawInclude.push(arg);
  }
}

if (!entryArg) {
  process.exit(2);
}

const entryPath = path.resolve(entryArg);
if (!fs.existsSync(entryPath)) {
  process.exit(2);
}

const rawJsRoot = process.env.MIRES_BINDGEN_JS_ROOT;
const jsRoot =
  typeof rawJsRoot === "string" && rawJsRoot.trim().length > 0
    ? path.resolve(rawJsRoot.trim())
    : null;

function loadTypeScript(targetPath) {
  // Node already walks ancestor node_modules directories for each anchor.
  const anchors = [];
  if (jsRoot) {
    anchors.push(path.join(jsRoot, "package.json"));
  }
  anchors.push(targetPath, path.join(process.cwd(), "package.json"));
  for (const anchor of anchors) {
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
  const searchDirs = [];
  if (jsRoot) {
    searchDirs.push(jsRoot);
  }
  const targetDir = path.dirname(targetPath);
  if (!searchDirs.includes(targetDir)) {
    searchDirs.push(targetDir);
  }
  let configPath = null;
  for (const dir of searchDirs) {
    configPath = ts.findConfigFile(dir, ts.sys.fileExists, "tsconfig.json");
    if (configPath) break;
  }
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

const projectDir =
  (loadedTsConfig && loadedTsConfig.basePath) || jsRoot || path.dirname(entryPath);
const compilerHost = ts.createCompilerHost(compilerOptions);
compilerHost.getCurrentDirectory = () => projectDir;
const program = ts.createProgram([entryPath], compilerOptions, compilerHost);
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

const exportEqualsSym =
  (moduleSym.exports && moduleSym.exports.get("export=")) ||
  (checker.getExportsOfModule(moduleSym) || []).find((e) => e.getName() === "export=");
const rawExports = exportEqualsSym ? [exportEqualsSym] : checker.getExportsOfModule(moduleSym);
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
  "Blob",
  "File",
  "FileList",
  "FormData",
  "URL",
  "URLSearchParams",
  "AbortSignal",
  "AbortController",
  "Request",
  "ReadableStream",
  "WritableStream",
  "TransformStream",
  "CustomEvent",
  "EventTarget",
  "MutationObserver",
  "ResizeObserver",
  "IntersectionObserver",
  "Performance",
  "Crypto",
  "SubtleCrypto",
  "Worker",
  "MessagePort",
  "WebSocket",
  "BroadcastChannel",
  "String",
  "Number",
  "Boolean",
  "BigInt",
  "DOMException",
  "SyntaxError",
  "ReferenceError",
  "URIError",
  "EvalError",
  "AggregateError",
  "BufferSource",
  "Transferable",
  "BodyInit",
  "HeadersInit",
  "RequestInit",
  "ResponseInit",
  "PromiseRejectionEvent",
  "ErrorEvent",
  "SubmitEvent",
  "ClipboardEvent",
  "DragEvent",
  "TouchEvent",
  "WheelEvent",
  "UIEvent",
  "AnimationEvent",
  "TransitionEvent",
  "CompositionEvent",
]);

// Exact set of stdlib DOM/Web bases resolved to `mires_web::*` in `emit/rust_type.rs` when
// `--use-mires-web` is enabled.
const PRESERVED_STDLIB_HERITAGE_BASES = new Set([
  "Window",
  "Location",
  "Document",
  "Node",
  "Text",
  "Comment",
  "Element",
  "HTMLElement",
  "SVGElement",
  "HTMLInputElement",
  "HTMLTextAreaElement",
  "HTMLSelectElement",
  "HTMLFormElement",
  "HTMLCanvasElement",
  "CanvasRenderingContext2D",
  "ImageData",
  "DOMTokenList",
  "CSSStyleDeclaration",
  "DOMRect",
  "DOMRectReadOnly",
  "NodeList",
  "NodeListOf",
  "HTMLCollection",
  "HTMLCollectionOf",
  "Event",
  "MouseEvent",
  "PointerEvent",
  "KeyboardEvent",
  "InputEvent",
  "Headers",
  "Storage",
  "History",
]);

const EVENT_STDLIB_BASES = new Set([
  "Event",
  "CustomEvent",
  "MouseEvent",
  "PointerEvent",
  "KeyboardEvent",
  "FocusEvent",
  "InputEvent",
  "UIEvent",
  "WheelEvent",
  "TouchEvent",
  "DragEvent",
  "ClipboardEvent",
  "AnimationEvent",
  "TransitionEvent",
  "CompositionEvent",
  "ErrorEvent",
  "SubmitEvent",
  "PromiseRejectionEvent",
]);

const EVENT_ESSENTIAL_MEMBERS = new Set([
  // Event / CustomEvent
  "detail",
  "preventDefault",
  "stopPropagation",
  "defaultPrevented",
  "target",
  "currentTarget",
  "type",
  "timeStamp",
  // MouseEvent / UIEvent / FocusEvent
  "clientX",
  "clientY",
  "pageX",
  "pageY",
  "screenX",
  "screenY",
  "offsetX",
  "offsetY",
  "movementX",
  "movementY",
  "button",
  "buttons",
  "altKey",
  "ctrlKey",
  "metaKey",
  "shiftKey",
  "relatedTarget",
  // KeyboardEvent
  "key",
  "code",
  "repeat",
  // WheelEvent
  "deltaX",
  "deltaY",
  "deltaZ",
  "deltaMode",
  // PointerEvent
  "pointerId",
  "pointerType",
  "isPrimary",
  "pressure",
  // TouchEvent
  "touches",
  "changedTouches",
  "targetTouches",
  // InputEvent
  "data",
  "inputType",
  // AnimationEvent / TransitionEvent
  "animationName",
  "propertyName",
  "elapsedTime",
]);

const CORE_JS_META_PROTOTYPES = new Set([
  "Promise",
  "PromiseLike",
  "String",
  "Number",
  "Boolean",
  "BigInt",
  "Function",
  "Object",
  "Symbol",
  "Iterable",
  "IterableIterator",
  "Iterator",
  "AsyncIterable",
  "AsyncIterator",
  "Generator",
  "AsyncGenerator",
]);

const GIANT_STDLIB_PROTOTYPES = new Set([
  // Core JS meta-prototypes & iterator protocols (never copy onto user objects/callables).
  ...CORE_JS_META_PROTOTYPES,
  // Massive DOM host/rendering prototypes and DOM mixins (hundreds of members; never copy
  // into user bindings when `--use-mires-web` is off or across union/intersection aliases).
  "Window",
  "Document",
  "HTMLElement",
  "SVGElement",
  "Element",
  "Node",
  "CSSStyleDeclaration",
  "Navigator",
  "CanvasRenderingContext2D",
  "WebGLRenderingContext",
  "WebGL2RenderingContext",
  "AudioContext",
  "BaseAudioContext",
  "GlobalEventHandlers",
  "WindowEventHandlers",
  "DocumentAndElementEventHandlers",
  "WindowOrWorkerGlobalScope",
  "WindowLocalStorage",
  "WindowSessionStorage",
  "ARIAMixin",
  "Animatable",
  "AnimationFrameProvider",
  "ChildNode",
  "ParentNode",
  "NonDocumentTypeChildNode",
  "NonElementParentNode",
  "Slottable",
  "InnerHTML",
  "ElementCSSInlineStyle",
  "ElementContentEditable",
  "HTMLOrSVGElement",
  "DocumentOrShadowRoot",
  "FontFaceSource",
  "XPathEvaluatorBase",
  "CanvasCompositing",
  "CanvasDrawImage",
  "CanvasDrawPath",
  "CanvasFillStrokeStyles",
  "CanvasFilters",
  "CanvasImageData",
  "CanvasImageSmoothing",
  "CanvasPath",
  "CanvasPathDrawingStyles",
  "CanvasRect",
  "CanvasSettings",
  "CanvasShadowStyles",
  "CanvasState",
  "CanvasText",
  "CanvasTextDrawingStyles",
  "CanvasTransform",
  "CanvasUserInterface",
  "NavigatorAutomationInformation",
  "NavigatorBadge",
  "NavigatorConcurrentHardware",
  "NavigatorContentUtils",
  "NavigatorCookies",
  "NavigatorID",
  "NavigatorLanguage",
  "NavigatorLocks",
  "NavigatorOnLine",
  "NavigatorPlugins",
  "NavigatorStorage",
]);

const CSSTYPE_BAG_INTERFACE_NAMES = new Set([
  "Properties",
  "PropertiesHyphen",
  "PropertiesFallback",
  "PropertiesHyphenFallback",
  "StandardProperties",
  "StandardPropertiesHyphen",
  "StandardLonghandProperties",
  "StandardLonghandPropertiesHyphen",
  "StandardShorthandProperties",
  "StandardShorthandPropertiesHyphen",
  "VendorProperties",
  "VendorPropertiesHyphen",
  "VendorLonghandProperties",
  "VendorLonghandPropertiesHyphen",
  "VendorShorthandProperties",
  "VendorShorthandPropertiesHyphen",
  "ObsoleteProperties",
  "ObsoletePropertiesHyphen",
  "SvgProperties",
  "SvgPropertiesHyphen",
  "SvgPropertiesFallback",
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

function isCssTypeFile(fileName) {
  const norm = fileName.replace(/\\/g, "/");
  return norm.includes("/csstype/") || norm.endsWith("/csstype/index.d.ts");
}

function isAmbientThirdPartyGlobalFile(fileName) {
  const norm = fileName.replace(/\\/g, "/");
  return (
    isReactTypeFile(norm) ||
    norm.includes("/@types/node/") ||
    norm.includes("/undici-types/") ||
    norm.includes("/@types/web/")
  );
}

function isStdLibFile(fileName) {
  const file = program.getSourceFile(fileName);
  return Boolean(file && program.isSourceFileDefaultLibrary(file));
}

function isStdLibDeclaredType(t) {
  if (!t) return false;
  const sym = t.getSymbol && t.getSymbol();
  if (!sym) return false;
  const name = sym.getName();
  if (!name || name === "__type" || name === "__object") return false;
  const decls = sym.getDeclarations() || [];
  if (decls.length === 0) return false;
  // A symbol only merges with `lib.*.d.ts` if it IS the global stdlib symbol (module-local
  // declarations with the same name create distinct symbols). Ambient augmentations from
  // `@types/react/global.d.ts` or `@types/node` must not disqualify stdlib recognition.
  return decls.some((d) => {
    if (!ts.isInterfaceDeclaration(d) && !ts.isClassDeclaration(d)) return false;
    const sf = d.getSourceFile();
    return Boolean(sf && isStdLibFile(sf.fileName));
  });
}

function isStdLibProperty(propSym) {
  const decls = propSym.getDeclarations();
  if (!decls || decls.length === 0) return false;
  return (
    decls.some((d) => {
      const sf = d.getSourceFile();
      return Boolean(sf && isStdLibFile(sf.fileName));
    }) &&
    decls.every((d) => {
      const sf = d.getSourceFile();
      return Boolean(
        sf && (isStdLibFile(sf.fileName) || isAmbientThirdPartyGlobalFile(sf.fileName))
      );
    })
  );
}

function isCssTypeProperty(propSym) {
  const decls = propSym.getDeclarations();
  if (!decls || decls.length === 0) return false;
  return decls.every((d) => {
    const sf = d.getSourceFile();
    return Boolean(sf && isCssTypeFile(sf.fileName));
  });
}

function isExplicitPropertyDeclIn(propSym, excludeFilePred) {
  const decls = propSym.getDeclarations() || [];
  return decls.some((d) => {
    const sf = d.getSourceFile();
    if (!sf || excludeFilePred(sf.fileName)) return false;
    return (
      ts.isPropertySignature(d) ||
      ts.isPropertyDeclaration(d) ||
      ts.isPropertyAssignment(d) ||
      ts.isShorthandPropertyAssignment(d) ||
      ts.isMethodSignature(d) ||
      ts.isMethodDeclaration(d) ||
      ts.isGetAccessorDeclaration(d) ||
      ts.isSetAccessorDeclaration(d)
    );
  });
}

function isExplicitNonReactPropDecl(propSym) {
  return isExplicitPropertyDeclIn(
    propSym,
    (fileName) => isReactTypeFile(fileName) || isStdLibFile(fileName)
  );
}

function isExplicitNonCssPropDecl(propSym) {
  return isExplicitPropertyDeclIn(
    propSym,
    (fileName) => isCssTypeFile(fileName) || isReactTypeFile(fileName) || isStdLibFile(fileName)
  );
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

const HTML_DOM_BASE = "React.HTMLAttributes<HTMLElement>";
const SVG_DOM_BASE = "React.SVGProps<SVGSVGElement>";

// Collect canonical DOM/HTML/SVG/ARIA property maps keyed per specific `domBase` from loaded
// `@types/react` files and canonical CSS property names from loaded `csstype` /
// `React.CSSProperties` files once per run so `Omit<HTMLAttributes, ...>` mapped props collapse
// only when the property belongs to THAT `domBase` with a matching canonical type.
const canonicalDomPropsByBase = new Map();
const canonicalSharedDomProps = new Map();
const canonicalCssPropNames = new Set();

(function collectCanonicalReactAndCssPropSets() {
  const DOM_IFACE_TO_BASE = new Map([
    ...SPECIFIC_HTML_DOM_BASES,
    ["HTMLAttributes", HTML_DOM_BASE],
    ["SVGAttributes", SVG_DOM_BASE],
    ["SVGProps", SVG_DOM_BASE],
  ]);

  function recordPropsInto(targetMap, ifaceNode, ifaceType) {
    const tpNames = new Set(
      (ifaceNode.typeParameters || []).map((tp) => tp.name && tp.name.text).filter(Boolean)
    );
    for (const prop of checker.getPropertiesOfType(ifaceType)) {
      const pName = prop.getName();
      if (targetMap.has(pName)) continue;
      const decl = (prop.getDeclarations() || [])[0];
      const pType = checker.getTypeOfSymbolAtLocation(prop, decl || ifaceNode);
      if (pType && !isErrorType(pType)) {
        const entryTpNames = new Set(tpNames);
        let cur = decl && decl.parent;
        while (cur) {
          if (ts.isInterfaceDeclaration(cur) && cur.typeParameters) {
            for (const tp of cur.typeParameters) {
              if (tp.name && tp.name.text) entryTpNames.add(tp.name.text);
            }
          }
          cur = cur.parent;
        }
        targetMap.set(pName, { type: pType, typeParamNames: entryTpNames });
      }
    }
  }

  function visitNode(node, isReactSf, isCssSf) {
    if (ts.isInterfaceDeclaration(node) && node.name) {
      const ifaceName = node.name.text;
      if (isReactSf) {
        const specificBase = DOM_IFACE_TO_BASE.get(ifaceName);
        if (specificBase || SHARED_DOM_ATTR_INTERFACES.has(ifaceName)) {
          const sym = checker.getSymbolAtLocation(node.name);
          if (sym) {
            const t = checker.getDeclaredTypeOfSymbol(sym);
            if (t && !isErrorType(t)) {
              if (specificBase) {
                let map = canonicalDomPropsByBase.get(specificBase);
                if (!map) {
                  map = new Map();
                  canonicalDomPropsByBase.set(specificBase, map);
                }
                recordPropsInto(map, node, t);
              } else {
                recordPropsInto(canonicalSharedDomProps, node, t);
              }
            }
          }
        }
      }
      if (
        (isCssSf && CSSTYPE_BAG_INTERFACE_NAMES.has(ifaceName)) ||
        (isReactSf && ifaceName === "CSSProperties")
      ) {
        const sym = checker.getSymbolAtLocation(node.name);
        if (sym) {
          const t = checker.getDeclaredTypeOfSymbol(sym);
          if (t && !isErrorType(t)) {
            for (const prop of checker.getPropertiesOfType(t)) {
              canonicalCssPropNames.add(prop.getName());
            }
          }
        }
      }
    }
    ts.forEachChild(node, (child) => visitNode(child, isReactSf, isCssSf));
  }

  for (const sf of program.getSourceFiles()) {
    const isReactSf = isReactTypeFile(sf.fileName);
    const isCssSf = isCssTypeFile(sf.fileName);
    if (isReactSf || isCssSf) {
      visitNode(sf, isReactSf, isCssSf);
    }
  }

  // Merge shared DOM/ARIA/Ref/Key attributes into every collected DOM base map (and ensure
  // HTML/SVG base maps exist whenever shared DOM attributes are present).
  if (canonicalSharedDomProps.size > 0) {
    if (!canonicalDomPropsByBase.has(HTML_DOM_BASE)) {
      canonicalDomPropsByBase.set(HTML_DOM_BASE, new Map());
    }
    if (!canonicalDomPropsByBase.has(SVG_DOM_BASE)) {
      canonicalDomPropsByBase.set(SVG_DOM_BASE, new Map());
    }
    for (const baseMap of canonicalDomPropsByBase.values()) {
      for (const [pName, entry] of canonicalSharedDomProps) {
        if (!baseMap.has(pName)) {
          baseMap.set(pName, entry);
        }
      }
    }
  }
})();

function isDirectCssPropertiesType(t) {
  if (!t || isErrorType(t)) return false;
  // A CSS properties bag (`CSS.Properties`, `CSS.StandardProperties`, ...) is always a
  // non-primitive object/interface (or intersection of interfaces), never a primitive, literal,
  // union, type parameter, or branded string/number value type like `CSS.Property.Color`.
  if (
    !(t.flags & (ts.TypeFlags.Object | ts.TypeFlags.Intersection)) ||
    (t.flags &
      (ts.TypeFlags.StringLike |
        ts.TypeFlags.NumberLike |
        ts.TypeFlags.BooleanLike |
        ts.TypeFlags.BigIntLike |
        ts.TypeFlags.ESSymbolLike |
        ts.TypeFlags.Union |
        ts.TypeFlags.TypeParameter |
        ts.TypeFlags.Any |
        ts.TypeFlags.Unknown |
        ts.TypeFlags.Void |
        ts.TypeFlags.Undefined |
        ts.TypeFlags.Null |
        ts.TypeFlags.Never))
  ) {
    return false;
  }
  if (isBrandedPrimitiveType(t)) return false;
  for (const sym of [t.aliasSymbol, t.getSymbol && t.getSymbol()]) {
    if (!sym) continue;
    const decls = sym.getDeclarations() || [];
    if (decls.length === 0) continue;
    if (!decls.every((d) => isCssTypeFile(d.getSourceFile().fileName))) continue;
    const n = sym.getName();
    if (CSSTYPE_BAG_INTERFACE_NAMES.has(n)) return true;
    const props = checker.getPropertiesOfType(t);
    if (props && props.filter(isCssTypeProperty).length >= 10) return true;
  }
  return false;
}

function detectCssPropertiesBase(props) {
  if (!props || props.length < 5) return false;
  let cssDeclCount = 0;
  let mappedCssCount = 0;
  for (const p of props) {
    if (isCssTypeProperty(p)) {
      cssDeclCount++;
      mappedCssCount++;
    } else if (canonicalCssPropNames.has(p.getName()) && !isExplicitNonCssPropDecl(p)) {
      mappedCssCount++;
    }
  }
  if (cssDeclCount >= 10) return true;
  if (canonicalCssPropNames.size >= 5) {
    const threshold = Math.min(25, Math.max(5, Math.floor(canonicalCssPropNames.size * 0.4)));
    if (mappedCssCount >= threshold) return true;
  }
  return false;
}

function isRedundantCssProp(propSym, propName) {
  if (isCssTypeProperty(propSym)) return true;
  return canonicalCssPropNames.has(propName) && !isExplicitNonCssPropDecl(propSym);
}

function isBrandedPrimitiveType(t) {
  if (!t || isErrorType(t)) return null;
  if (t.flags & ts.TypeFlags.TypeParameter) return null;
  const sym = t.getSymbol && t.getSymbol();
  if (sym && isStdLibDeclaredType(t)) {
    const n = sym.getName();
    if (n === "String") return "string";
    if (n === "Number") return "number";
    if (n === "Boolean") return "boolean";
    if (n === "BigInt") return "bigint";
  }
  if (t.flags & ts.TypeFlags.Intersection) {
    for (const part of t.types || []) {
      if (part.flags & ts.TypeFlags.StringLike) return "string";
      if (part.flags & ts.TypeFlags.NumberLike) return "number";
      if (part.flags & ts.TypeFlags.BooleanLike) return "boolean";
      if (part.flags & ts.TypeFlags.BigIntLike) return "bigint";
      const psym = part.getSymbol && part.getSymbol();
      if (psym && isStdLibDeclaredType(part)) {
        const pn = psym.getName();
        if (pn === "String") return "string";
        if (pn === "Number") return "number";
        if (pn === "Boolean") return "boolean";
        if (pn === "BigInt") return "bigint";
      }
    }
  }
  if (
    t.flags &
    (ts.TypeFlags.Conditional | ts.TypeFlags.IndexedAccess | ts.TypeFlags.Substitution)
  ) {
    const bc = checker.getBaseConstraintOfType && checker.getBaseConstraintOfType(t);
    if (bc && !isErrorType(bc)) {
      if (bc.flags & ts.TypeFlags.StringLike) return "string";
      const bsym = bc.getSymbol && bc.getSymbol();
      if (bsym && bsym.getName() === "String" && isStdLibDeclaredType(bc)) return "string";
    }
  }
  return null;
}

function isCustomEventType(t) {
  if (!t || isErrorType(t)) return false;
  const sym = t.getSymbol && t.getSymbol();
  return Boolean(sym && sym.getName() === "CustomEvent" && isStdLibDeclaredType(t));
}

function isErrorType(t) {
  return Boolean(t && (t.flags & ts.TypeFlags.Any) && t.intrinsicName === "error");
}

function isDefaultExportName(name) {
  return name === "default" || name === "export=";
}

function isUsableDefaultIdent(name) {
  return Boolean(name && isValidIdent(name) && name !== "default" && !/^_+$/.test(name));
}

function derefAlias(sym) {
  if (!sym) return sym;
  if (!(sym.flags & ts.SymbolFlags.Alias)) return sym;
  try {
    const direct = checker.getAliasedSymbol(sym);
    if (
      direct &&
      direct !== sym &&
      !(
        direct.flags === (ts.SymbolFlags.Property | ts.SymbolFlags.Transient) &&
        direct.getName() === "unknown"
      )
    ) {
      return direct;
    }
  } catch {
    // Fall through to iterative step resolution below.
  }
  // Iterative resolution via `getImmediateAliasedSymbol` handles circular re-export chains
  // (e.g. `index.d.ts` -> `index.default.d.ts` -> `import * as _ from "./index"`) where
  // `getAliasedSymbol` collapses to TypeScript's sentinel `unknownSymbol`.
  const seen = new Set();
  let cur = sym;
  while (cur && (cur.flags & ts.SymbolFlags.Alias) && !seen.has(cur)) {
    seen.add(cur);
    let next;
    try {
      next = checker.getImmediateAliasedSymbol(cur);
    } catch {
      break;
    }
    if (!next || seen.has(next)) break;
    cur = next;
  }
  return cur;
}

function isValidIdent(name) {
  return /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(name);
}

function formatPropName(name) {
  return isValidIdent(name) ? name : JSON.stringify(name);
}

function trimDocCommentText(rawText) {
  if (!rawText) return "";
  const MDN_META_PREFIXES = [
    "**Syntax**:",
    "**Initial value**:",
    "**Applies to**:",
    "**Inherited**:",
    "**Percentages**:",
    "**Computed value**:",
    "**Animation type**:",
    "**Canonical order**:",
    "**Media**:",
  ];
  const kept = [];
  let inFence = false;
  let skipBlock = false;
  for (const rawLine of rawText.split(/\r?\n/)) {
    const line = rawLine.trimEnd();
    const trimmed = line.trimStart();
    if (trimmed.startsWith("```")) {
      inFence = !inFence;
      skipBlock = false;
      kept.push(line);
      continue;
    }
    if (inFence) {
      kept.push(line);
      continue;
    }
    if (!trimmed) {
      skipBlock = false;
      if (kept.length > 0 && kept[kept.length - 1] !== "") {
        kept.push("");
      }
      continue;
    }
    if (
      MDN_META_PREFIXES.some((p) => trimmed.startsWith(p)) ||
      (trimmed.startsWith("@see ") && trimmed.includes("developer.mozilla.org")) ||
      trimmed.startsWith("https://developer.mozilla.org/") ||
      trimmed.startsWith("[MDN Reference](https://developer.mozilla.org/")
    ) {
      skipBlock = true;
      continue;
    }
    if (skipBlock) {
      if (
        trimmed.startsWith("https://developer.mozilla.org/") ||
        trimmed.startsWith("|") ||
        trimmed.startsWith("-") ||
        trimmed.startsWith("*") ||
        trimmed.startsWith("`")
      ) {
        continue;
      }
      skipBlock = false;
    }
    if (trimmed.startsWith("|") && (trimmed.match(/\|/g) || []).length >= 2) {
      continue;
    }
    if (trimmed === "---" || trimmed === "***") {
      continue;
    }
    kept.push(line);
  }
  while (kept.length > 0 && kept[kept.length - 1] === "") {
    kept.pop();
  }
  return kept.join("\n").trim();
}

function formatDocComment(sym, indent, extraLines = []) {
  const parts = [];
  if (sym) {
    try {
      const docParts = sym.getDocumentationComment(checker);
      const cleaned = trimDocCommentText(ts.displayPartsToString(docParts).trim());
      if (cleaned) parts.push(cleaned);
    } catch {
      // ignore doc extraction errors
    }
  }
  for (const line of extraLines) {
    if (line) parts.push(line);
  }
  const text = parts.join("\n").trim();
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

function splitUndefinedFromType(t) {
  if (!t) return { arms: [], hasNull: false };
  const rawArms = t.flags & ts.TypeFlags.Union ? t.types : [t];
  const arms = [];
  let hasNull = false;
  for (const arm of rawArms) {
    if (arm.flags & (ts.TypeFlags.Undefined | ts.TypeFlags.Never)) continue;
    if (arm.flags & ts.TypeFlags.Null) {
      hasNull = true;
      continue;
    }
    arms.push(arm);
  }
  return { arms, hasNull };
}

function isTypeEquivalentToCanonical(propType, canonType, typeParamNames, depth = 0) {
  if (!propType || !canonType || depth > 5) return false;
  if (propType === canonType) return true;

  const pInfo = splitUndefinedFromType(propType);
  const cInfo = splitUndefinedFromType(canonType);
  if (pInfo.hasNull !== cInfo.hasNull) return false;
  if (pInfo.arms.length === 0 && cInfo.arms.length === 0) return true;
  if (pInfo.arms.length === 0 || cInfo.arms.length === 0) return false;

  if (pInfo.arms.length === 1 && cInfo.arms.length === 1) {
    const pCore = pInfo.arms[0];
    const cCore = cInfo.arms[0];
    if (pCore === cCore) return true;
    // Allow an uninstantiated DOM element type parameter `T` in `@types/react` (`DOMAttributes<T>`)
    // to match a concrete stdlib DOM element type (`HTMLButtonElement`, `HTMLDivElement`, ...).
    if (cCore.flags & ts.TypeFlags.TypeParameter) {
      const cSym = cCore.getSymbol && cCore.getSymbol();
      if (cSym && typeParamNames.has(cSym.getName())) {
        return Boolean(
          (pCore.flags & ts.TypeFlags.TypeParameter) ||
            isStdLibDeclaredType(pCore) ||
            (pCore.flags & ts.TypeFlags.Any)
        );
      }
    }
    // Mutual assignability (ignoring `undefined` only): prevents narrower literal subtypes like
    // `"primary" | "secondary"` from matching canonical `string`.
    if (typeof checker.isTypeAssignableTo === "function") {
      try {
        if (
          checker.isTypeAssignableTo(pCore, cCore) &&
          checker.isTypeAssignableTo(cCore, pCore)
        ) {
          return true;
        }
      } catch {
        // Fall through to structural comparison.
      }
    }
    if (typeParamNames.size > 0) {
      const pSym = pCore.aliasSymbol || (pCore.getSymbol && pCore.getSymbol());
      const cSym = cCore.aliasSymbol || (cCore.getSymbol && cCore.getSymbol());
      if (pSym && cSym && pSym === cSym) {
        const pArgs = getTypeArguments(pCore) || [];
        const cArgs = getTypeArguments(cCore) || [];
        if (pArgs.length === cArgs.length && cArgs.length > 0) {
          return cArgs.every((ca, i) =>
            isTypeEquivalentToCanonical(pArgs[i], ca, typeParamNames, depth + 1)
          );
        }
      }
      const pCalls = pCore.getCallSignatures ? pCore.getCallSignatures() : [];
      const cCalls = cCore.getCallSignatures ? cCore.getCallSignatures() : [];
      if (pCalls.length === 1 && cCalls.length === 1) {
        const pParams = pCalls[0].getParameters();
        const cParams = cCalls[0].getParameters();
        if (pParams.length === cParams.length) {
          const paramsOk = cParams.every((cp, i) => {
            const pDecl = (pParams[i].getDeclarations() || [])[0];
            const cDecl = (cp.getDeclarations() || [])[0];
            const pt = checker.getTypeOfSymbolAtLocation(pParams[i], pDecl || sourceFile);
            const ct = checker.getTypeOfSymbolAtLocation(cp, cDecl || sourceFile);
            return isTypeEquivalentToCanonical(pt, ct, typeParamNames, depth + 1);
          });
          if (paramsOk) {
            return isTypeEquivalentToCanonical(
              pCalls[0].getReturnType(),
              cCalls[0].getReturnType(),
              typeParamNames,
              depth + 1
            );
          }
        }
      }
    }
    return false;
  }

  // Union types: first try mutual assignability when no type parameters prevent it.
  if (typeof checker.isTypeAssignableTo === "function") {
    try {
      // Check non-undefined union assignability via full types only if both have same optionality
      // or compare arms pairwise below.
      const pNonUndef = checker.getNonNullableType ? checker.getNonNullableType(propType) : propType;
      const cNonUndef = checker.getNonNullableType ? checker.getNonNullableType(canonType) : canonType;
      if (
        pNonUndef &&
        cNonUndef &&
        checker.isTypeAssignableTo(pNonUndef, cNonUndef) &&
        checker.isTypeAssignableTo(cNonUndef, pNonUndef)
      ) {
        return true;
      }
    } catch {
      // Fall through to pairwise arm matching.
    }
  }
  if (pInfo.arms.length !== cInfo.arms.length) return false;
  return (
    pInfo.arms.every((pa) =>
      cInfo.arms.some((ca) => isTypeEquivalentToCanonical(pa, ca, typeParamNames, depth + 1))
    ) &&
    cInfo.arms.every((ca) =>
      pInfo.arms.some((pa) => isTypeEquivalentToCanonical(pa, ca, typeParamNames, depth + 1))
    )
  );
}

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
    return HTML_DOM_BASE;
  }
  if (sawSvg && !sawHtml) {
    return SVG_DOM_BASE;
  }
  if (sawHtml || sawSharedDom) {
    return HTML_DOM_BASE;
  }
  // Defeat custom `Omit<HTMLAttributes, ...>` / mapped DOM prop wrappers whose mapped property
  // symbols carry empty declarations (`decls.length === 0`) by matching against canonical per-base
  // maps collected directly from `@types/react`.
  const htmlMap = canonicalDomPropsByBase.get(HTML_DOM_BASE);
  const svgMap = canonicalDomPropsByBase.get(SVG_DOM_BASE);
  const htmlSize = htmlMap ? htmlMap.size : 0;
  const svgSize = svgMap ? svgMap.size : 0;
  if (htmlSize >= 3 || svgSize >= 3) {
    let htmlMatches = 0;
    let svgMatches = 0;
    let svgOnlyMatches = 0;
    for (const prop of props) {
      if (isExplicitNonReactPropDecl(prop)) continue;
      const pName = prop.getName();
      const inHtml = Boolean(htmlMap && htmlMap.has(pName));
      const inSvg = Boolean(svgMap && svgMap.has(pName));
      if (inHtml) htmlMatches++;
      if (inSvg) svgMatches++;
      if (inSvg && !inHtml) svgOnlyMatches++;
    }
    const htmlThreshold = Math.min(20, Math.max(3, Math.floor(htmlSize * 0.5)));
    const svgThreshold = Math.min(20, Math.max(3, Math.floor(svgSize * 0.5)));
    if (svgOnlyMatches >= 2 && svgMatches >= svgThreshold) {
      return SVG_DOM_BASE;
    }
    if (htmlMatches >= htmlThreshold) {
      return HTML_DOM_BASE;
    }
  }
  return null;
}

function isRedundantDomProp(propSym, propName, domBase, propType) {
  if (!domBase) return false;
  if (isReactDomAttrProperty(propSym)) return true;
  if (isExplicitNonReactPropDecl(propSym)) return false;
  const fallbackBase = domBase === SVG_DOM_BASE ? SVG_DOM_BASE : HTML_DOM_BASE;
  const canonicalMap =
    canonicalDomPropsByBase.get(domBase) || canonicalDomPropsByBase.get(fallbackBase);
  if (!canonicalMap) return false;
  const canonEntry = canonicalMap.get(propName);
  if (!canonEntry) return false;
  if (!propType || isErrorType(propType)) return false;
  // Only drop a synthetic/mapped prop when its resolved type matches the canonical DOM attribute
  // type for this specific `domBase` (never dropping narrowed CVA variants like `color` or `size`).
  return isTypeEquivalentToCanonical(propType, canonEntry.type, canonEntry.typeParamNames, 0);
}

function isBrandedStringIntersectionType(t) {
  if (!t || !(t.flags & ts.TypeFlags.Intersection)) return false;
  const parts = t.types || [];
  let hasString = false;
  for (const part of parts) {
    if (part.flags & ts.TypeFlags.String) {
      hasString = true;
    } else if (part.flags & ts.TypeFlags.Object) {
      const props = checker.getPropertiesOfType(part);
      const calls = part.getCallSignatures ? part.getCallSignatures() : [];
      const ctors = part.getConstructSignatures ? part.getConstructSignatures() : [];
      const strIdx = checker.getIndexTypeOfType(part, ts.IndexKind.String);
      const numIdx = checker.getIndexTypeOfType(part, ts.IndexKind.Number);
      if (props.length > 0 || calls.length > 0 || ctors.length > 0 || strIdx || numIdx) {
        return false;
      }
    } else {
      return false;
    }
  }
  return hasString;
}

function classifyStringLiteralUnion(t) {
  if (!t || isErrorType(t)) return null;
  if (t.isStringLiteral && t.isStringLiteral()) {
    return {
      lits: [t.value],
      hasNull: false,
      hasUndefined: false,
      hasNullish: false,
      isOpenString: false,
    };
  }
  if (!(t.flags & ts.TypeFlags.Union)) return null;
  const seen = new Set();
  const lits = [];
  let hasNull = false;
  let hasUndefined = false;
  let isOpenString = false;
  for (const arm of t.types) {
    if (arm.flags & ts.TypeFlags.Never) {
      continue;
    } else if (arm.flags & ts.TypeFlags.Null) {
      hasNull = true;
    } else if (arm.flags & ts.TypeFlags.Undefined) {
      hasUndefined = true;
    } else if (arm.isStringLiteral && arm.isStringLiteral()) {
      if (!seen.has(arm.value)) {
        seen.add(arm.value);
        lits.push(arm.value);
      }
    } else if ((arm.flags & ts.TypeFlags.String) || isBrandedStringIntersectionType(arm)) {
      isOpenString = true;
    } else {
      return null;
    }
  }
  if (lits.length === 0) return null;
  return {
    lits,
    hasNull,
    hasUndefined,
    hasNullish: hasNull || hasUndefined,
    isOpenString,
  };
}

function isStringLiteralUnion(t) {
  const info = classifyStringLiteralUnion(t);
  if (!info || info.isOpenString || info.lits.length < 2) return null;
  return { lits: info.lits, hasNullish: info.hasNullish };
}

function isReactNodeOrRenderFnUnion(t) {
  if (!t || !(t.flags & ts.TypeFlags.Union)) return false;
  let sawReactNodeArm = false;
  let sawRenderFnArm = false;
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
    if (isReactElementType(arm)) {
      sawReactNodeArm = true;
      continue;
    }
    const callSigs = arm.getCallSignatures ? arm.getCallSignatures() : [];
    if (callSigs.length > 0 && callSigs.every((sig) => isReactElementType(sig.getReturnType()))) {
      sawRenderFnArm = true;
      continue;
    }
    return false;
  }
  return sawReactNodeArm && sawRenderFnArm;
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
const emittedTypeNames = new Set();
const allocatedTopLevelNames = new Set();
const topLevelExportedSymbols = new Map();
const selectedTopLevelSymbols = new Map();
const supportNameBySymbol = new Map();
const emittedSupportSymbols = new Set();
const exportedNominalTypeMap = new Map();
const localImportAliasesByTarget = new Map();
const supportQueue = [];
const queuedSymbols = new Set();
const MAX_SUPPORT_TYPES = 4000;
let supportCount = 0;
let sawReactImport = false;
const tscWarnings = [];
const seenTscWarnings = new Set();

function addTscWarning(owner, message) {
  const cleanOwner = typeof owner === "string" ? owner.replace(/[\r\n\t]+/g, " ").trim() : "";
  const cleanMsg = String(message).replace(/[\r\n\t]+/g, " ").trim();
  if (!cleanMsg) return;
  const key = `${cleanOwner}\t${cleanMsg}`;
  if (seenTscWarnings.has(key)) return;
  seenTscWarnings.add(key);
  tscWarnings.push({ owner: cleanOwner, message: cleanMsg });
}
let sawCustomEventRef = false;
let sawBrokenExport = false;

function allocateSupportName(target) {
  const existing = supportNameBySymbol.get(target);
  if (existing) return existing;
  const base = target.getName();
  let chosen = base;
  if (allocatedTopLevelNames.has(chosen) || emittedNames.has(chosen)) {
    let n = 2;
    while (
      allocatedTopLevelNames.has(`${base}_${n}`) ||
      emittedNames.has(`${base}_${n}`)
    ) {
      n++;
    }
    chosen = `${base}_${n}`;
  }
  allocatedTopLevelNames.add(chosen);
  supportNameBySymbol.set(target, chosen);
  return chosen;
}

function isIdentUsedInText(text, name) {
  if (!text || !name) return false;
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return new RegExp(`(?<![A-Za-z0-9_$])${escaped}(?![A-Za-z0-9_$])`).test(text);
}

function getOwnNonStdLibProperties(typeObj) {
  if (!typeObj || isErrorType(typeObj)) return [];
  return checker
    .getPropertiesOfType(typeObj)
    .filter((p) => !isStdLibProperty(p) && !p.getName().startsWith("__@"));
}

function formatCallSigTypeParams(sig) {
  const sDecl = sig && sig.getDeclaration && sig.getDeclaration();
  return sDecl && sDecl.typeParameters ? formatTypeParams(sDecl.typeParameters) : "";
}

function formatCallSigReturn(sig, fallbackNode) {
  const sDecl = sig && sig.getDeclaration && sig.getDeclaration();
  return typeToCleanString(sig.getReturnType(), sDecl || fallbackNode || sourceFile, {
    typeNode: sDecl && sDecl.type ? sDecl.type : undefined,
  });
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
    if (isBrandedPrimitiveType(aliasType) || isStdLibDeclaredType(aliasType)) return false;
    if (
      isStringLiteralUnion(aliasType) &&
      (!aliasDecl || !aliasDecl.typeParameters || aliasDecl.typeParameters.length === 0)
    ) {
      return true;
    }
    const props = getEmittableAliasProperties(aliasType);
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
    const isPrimOrTupleOrArray =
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
      checker.isTupleType(aliasType);
    return !isPrimOrTupleOrArray && props.length > 0;
  }
  return false;
}

const activeScopeSymbols = new Set();

function registerExportedNominalSymbol(exportName, sym) {
  const target = derefAlias(sym);
  if (!target || !isNominalTypeSymbol(target)) return;
  const declName = isDefaultExportName(exportName)
    ? isUsableDefaultIdent(target.getName())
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

function enqueueSupportSymbol(sym, renderedText, renamesOut) {
  if (!sym) return null;
  const target = derefAlias(sym);
  if (!target) return null;
  if (target.flags & ts.SymbolFlags.TypeParameter) return null;
  const name = target.getName();
  if (name === "CustomEvent") {
    sawCustomEventRef = true;
    return null;
  }
  if (!isValidIdent(name) || BUILTIN_GLOBAL_TYPES.has(name) || REACT_TYPE_NAMES.has(name)) {
    return null;
  }
  if (renderedText !== undefined) {
    const topName = topLevelExportedSymbols.get(target);
    let used =
      isIdentUsedInText(renderedText, name) ||
      isIdentUsedInText(renderedText, sym.getName()) ||
      Boolean(topName && isIdentUsedInText(renderedText, topName));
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
    if (!used) return null;
  }
  const exported = useExportedType(target);
  if (exported) return exported;
  const topExportedName = topLevelExportedSymbols.get(target);
  if (topExportedName) {
    if (
      includeRoots.size &&
      !selectedTopLevelSymbols.has(target) &&
      !emittedNames.has(topExportedName) &&
      !queuedSymbols.has(target)
    ) {
      const isPureNamespace =
        Boolean(target.flags & (ts.SymbolFlags.NamespaceModule | ts.SymbolFlags.ValueModule)) &&
        !(
          target.flags &
          (ts.SymbolFlags.Interface |
            ts.SymbolFlags.TypeAlias |
            ts.SymbolFlags.Class |
            ts.SymbolFlags.RegularEnum |
            ts.SymbolFlags.ConstEnum |
            ts.SymbolFlags.Function |
            ts.SymbolFlags.Variable |
            ts.SymbolFlags.BlockScopedVariable)
        );
      if (!isPureNamespace) {
        queuedSymbols.add(target);
        supportQueue.push({ name: topExportedName, sym: target });
      }
    }
    if (renamesOut && topExportedName !== name && renderedText !== undefined && isIdentUsedInText(renderedText, name)) {
      let set = renamesOut.get(name);
      if (!set) {
        set = new Set();
        renamesOut.set(name, set);
      }
      set.add(topExportedName);
    }
    return topExportedName;
  }
  if (target.parent && target.parent.exports) {
    const parentDecls = target.parent.getDeclarations() || [];
    const isDeclaredNamespace = parentDecls.some((d) => ts.isModuleDeclaration(d));
    const parentExport = target.parent.exports.get(name);
    const isExportedMemberOfParent = Boolean(
      isDeclaredNamespace && parentExport && derefAlias(parentExport) === target
    );
    if (isExportedMemberOfParent) {
      if (activeScopeSymbols.has(target.parent)) {
        return null;
      }
      const parentExportedName = topLevelExportedSymbols.get(target.parent);
      if (
        parentExportedName &&
        renderedText !== undefined &&
        isIdentUsedInText(renderedText, `${parentExportedName}.${name}`)
      ) {
        return null;
      }
    }
  }
  const decls = target.getDeclarations() || [];
  if (decls.length === 0) return null;
  if (
    decls.every(
      (d) =>
        isStdLibFile(d.getSourceFile().fileName) ||
        isReactTypeFile(d.getSourceFile().fileName) ||
        isCssTypeFile(d.getSourceFile().fileName)
    )
  ) {
    return null;
  }
  if (queuedSymbols.has(target)) {
    const chosen = supportNameBySymbol.get(target) || name;
    if (renamesOut && chosen !== name) {
      let set = renamesOut.get(name);
      if (!set) {
        set = new Set();
        renamesOut.set(name, set);
      }
      set.add(chosen);
    }
    return chosen;
  }
  if (supportCount >= MAX_SUPPORT_TYPES) return null;
  const chosen = allocateSupportName(target);
  queuedSymbols.add(target);
  supportCount++;
  supportQueue.push({ name: chosen, sym: target });
  if (renamesOut && chosen !== name) {
    let set = renamesOut.get(name);
    if (!set) {
      set = new Set();
      renamesOut.set(name, set);
    }
    set.add(chosen);
  }
  return chosen;
}

function collectReferencedSymbols(t, renderedText, depth, seenTypes, renamesOut) {
  if (!t || depth > 5 || seenTypes.has(t)) return;
  if (t.flags & ts.TypeFlags.TypeParameter) return;
  seenTypes.add(t);
  const aliasSym = t.aliasSymbol;
  if (aliasSym) {
    enqueueSupportSymbol(aliasSym, renderedText, renamesOut);
    for (const arg of t.aliasTypeArguments || []) {
      collectReferencedSymbols(arg, renderedText, depth + 1, seenTypes, renamesOut);
    }
  }
  if (t.flags & (ts.TypeFlags.Union | ts.TypeFlags.Intersection)) {
    for (const sub of t.types || []) {
      collectReferencedSymbols(sub, renderedText, depth + 1, seenTypes, renamesOut);
    }
    return;
  }
  if (aliasSym) {
    const aliasTarget = derefAlias(aliasSym);
    const aliasTopName = aliasTarget ? topLevelExportedSymbols.get(aliasTarget) : null;
    const aliasReferenced =
      renderedText === undefined ||
      isIdentUsedInText(renderedText, aliasSym.getName()) ||
      Boolean(aliasTarget && isIdentUsedInText(renderedText, aliasTarget.getName())) ||
      Boolean(aliasTopName && isIdentUsedInText(renderedText, aliasTopName));
    if (aliasReferenced) return;
  }
  const sym = t.getSymbol();
  if (sym) {
    const symName = sym.getName();
    if (symName === "CustomEvent") {
      sawCustomEventRef = true;
    }
    const decls = sym.getDeclarations() || [];
    const isAnon = symName === "__type" || symName === "__object";
    if (!isAnon && decls.length > 0) {
      const hasStdLibDecl = decls.some((d) => isStdLibFile(d.getSourceFile().fileName));
      if (!hasStdLibDecl && decls.some((d) => isReactTypeFile(d.getSourceFile().fileName))) {
        sawReactImport = true;
      } else if (
        !hasStdLibDecl &&
        !decls.every(
          (d) =>
            isStdLibFile(d.getSourceFile().fileName) ||
            isCssTypeFile(d.getSourceFile().fileName)
        )
      ) {
        enqueueSupportSymbol(sym, renderedText, renamesOut);
      }
    }
  }
  if (t.typeArguments) {
    for (const arg of t.typeArguments) {
      collectReferencedSymbols(arg, renderedText, depth + 1, seenTypes, renamesOut);
    }
  }
  if (t.getCallSignatures) {
    for (const sig of t.getCallSignatures()) {
      for (const p of sig.getParameters()) {
        collectReferencedSymbols(
          checker.getTypeOfSymbolAtLocation(p, sourceFile),
          renderedText,
          depth + 1,
          seenTypes,
          renamesOut
        );
      }
      collectReferencedSymbols(sig.getReturnType(), renderedText, depth + 1, seenTypes, renamesOut);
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
  if (/\bCustomEvent\b/.test(text)) {
    sawCustomEventRef = true;
  }
  if (typeObj) {
    const renames = new Map();
    collectReferencedSymbols(typeObj, text, 0, new Set(), renames);
    for (const [origName, chosenSet] of renames) {
      if (chosenSet.size !== 1) continue;
      const chosenName = chosenSet.values().next().value;
      if (chosenName === origName) continue;
      const escaped = origName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      // Replace type references while leaving object property keys (`foo:` / `foo?:`) intact.
      text = text.replace(
        new RegExp(`(?<![A-Za-z0-9_$.])${escaped}(?![A-Za-z0-9_$])(?!\\s*\\??:)`, "g"),
        chosenName
      );
    }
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
  const depth = opts._depth || 0;

  // Collapse direct `csstype` CSS property-bag interfaces (`CSS.Properties`, `CSS.StandardProperties`)
  // to `React.CSSProperties` (or `Record<string, unknown>` in non-React mode).
  if (isDirectCssPropertiesType(t)) {
    if (reactFlag) {
      sawReactImport = true;
      return "React.CSSProperties";
    }
    return "Record<string, unknown>";
  }

  // Normalize branded / boxed stdlib primitive types (`string & { __brand: ... }`, `String`) cleanly.
  if (!opts.inTypeAlias) {
    const brandedPrim = isBrandedPrimitiveType(t);
    if (brandedPrim) return brandedPrim;
  }

  if (!opts.inTypeAlias && opts.typeNode) {
    const preserved = tryPreserveNominalTypeNode(opts.typeNode, t, enclosingNode);
    if (preserved) return preserved;
  }

  // Classify string-literal unions (including generic aliases such as `OverridableStringUnion`
  // and open unions `'a' | 'b' | (string & {})`) BEFORE checking `aliasTypeArguments` so generic
  // string-union helpers never degrade to unexpanded alias references.
  const strUnionInfo = classifyStringLiteralUnion(t);
  if (strUnionInfo) {
    if (strUnionInfo.isOpenString) {
      if (opts.knownLiteralsOut) {
        opts.knownLiteralsOut.push(...strUnionInfo.lits);
      }
      const parts = ["string"];
      if (strUnionInfo.hasNull) parts.push("null");
      if (strUnionInfo.hasUndefined && !opts.isOptionalProp) parts.push("undefined");
      return parts.join(" | ");
    }
    // Preserve non-generic named string-literal union aliases (`export type Mode = "a" | "b"`)
    // even when wrapped in `| undefined` on an optional property so Rust emits typed enums,
    // while expanding generic aliases (`OverridableStringUnion<...>`) into their literal union.
    const aliasCheckType =
      t.aliasSymbol || !checker.getNonNullableType ? t : checker.getNonNullableType(t) || t;
    const hasGenericAliasArgs = Boolean(
      aliasCheckType.aliasTypeArguments && aliasCheckType.aliasTypeArguments.length > 0
    );
    if (
      !opts.inTypeAlias &&
      !hasGenericAliasArgs &&
      strUnionInfo.lits.length >= 2 &&
      aliasCheckType.aliasSymbol &&
      isValidIdent(aliasCheckType.aliasSymbol.getName())
    ) {
      const aliasTarget = derefAlias(aliasCheckType.aliasSymbol);
      const exportedName = aliasTarget && useExportedType(aliasTarget);
      const named =
        exportedName ||
        enqueueSupportSymbol(aliasCheckType.aliasSymbol, aliasCheckType.aliasSymbol.getName());
      if (named) {
        const parts = [named];
        if (strUnionInfo.hasNull) parts.push("null");
        if (strUnionInfo.hasUndefined && !opts.isOptionalProp) parts.push("undefined");
        return parts.join(" | ");
      }
    }
    if (strUnionInfo.lits.length >= 2 || hasGenericAliasArgs) {
      const parts = strUnionInfo.lits.map((s) => JSON.stringify(s));
      if (strUnionInfo.hasNull) parts.push("null");
      if (strUnionInfo.hasUndefined && !opts.isOptionalProp) parts.push("undefined");
      return parts.join(" | ");
    }
  }
  // Preserve exported nominal aliases by name instead of expanding inline.
  if (!opts.inTypeAlias && t.aliasSymbol && isValidIdent(t.aliasSymbol.getName())) {
    const aliasTarget = derefAlias(t.aliasSymbol);
    const exportedName = aliasTarget && useExportedType(aliasTarget);
    if (exportedName && (!t.aliasTypeArguments || t.aliasTypeArguments.length === 0)) {
      return exportedName;
    }
  }
  // Preserve `React.CSSProperties`, `React.ReactNode`, `React.ReactElement`, `React.Ref`,
  // `React.ForwardRefExoticComponent<P>`, `React.MemoExoticComponent<T>`, etc.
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

  // If this type directly refers to a disambiguated non-exported support symbol, emit its
  // disambiguated name directly with rendered type arguments.
  if (!opts.inTypeAlias && depth < 8) {
    const directSym = t.aliasSymbol || (t.getSymbol && t.getSymbol());
    const directTarget = directSym && derefAlias(directSym);
    if (directTarget && isValidIdent(directTarget.getName())) {
      const chosen = supportNameBySymbol.get(directTarget);
      if (chosen && chosen !== directTarget.getName()) {
        const args = getTypeArguments(t);
        if (args && args.length > 0) {
          const renderedArgs = args
            .map((a) => typeToCleanString(a, enclosingNode, { _depth: depth + 1 }))
            .join(", ");
          return `${chosen}<${renderedArgs}>`;
        }
        return chosen;
      }
    }
  }

  // Expand anonymous single-call-signature function types whose trailing rest parameter is a
  // fixed tuple (e.g. `(...args: [value: string, opts?: Opts]) => void`).
  if (!opts.inTypeAlias && depth < 8 && !t.aliasSymbol && t.getCallSignatures) {
    const fnSigs = t.getCallSignatures();
    const fnProps = t.getProperties ? t.getProperties() : [];
    const fnCtors = t.getConstructSignatures ? t.getConstructSignatures() : [];
    if (
      fnSigs.length === 1 &&
      fnProps.length === 0 &&
      fnCtors.length === 0 &&
      signatureHasExpandableTupleRest(fnSigs[0], enclosingNode || sourceFile)
    ) {
      const sig = fnSigs[0];
      const sDecl = sig.getDeclaration && sig.getDeclaration();
      const mTps = formatCallSigTypeParams(sig);
      const paramsStr = formatSignatureParams(sig, sDecl || enclosingNode || sourceFile);
      const retStr = typeToCleanString(sig.getReturnType(), sDecl || enclosingNode || sourceFile, {
        _depth: depth + 1,
      });
      return `${mTps}(${paramsStr}) => ${retStr}`;
    }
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

function stripUndefinedFromTsType(ty) {
  if (!ty || !ty.isUnion || !ty.isUnion()) return ty;
  const nonUndef = ty.types.filter((a) => !(a.flags & ts.TypeFlags.Undefined));
  if (nonUndef.length === 1) return nonUndef[0];
  return ty;
}

function inspectFixedTupleType(t) {
  if (!t || !checker.isTupleType(t)) return null;
  const target = t.target;
  if (!target) return null;
  const elementFlags = target.elementFlags || [];
  if (elementFlags.length > 4) return null;
  const restOrVariadic = ts.ElementFlags
    ? ts.ElementFlags.Rest | ts.ElementFlags.Variadic
    : 12;
  const optFlag = ts.ElementFlags ? ts.ElementFlags.Optional : 2;
  let seenOpt = false;
  for (const f of elementFlags) {
    if (f & restOrVariadic) return null;
    const isOpt = Boolean(f & optFlag);
    if (isOpt) {
      seenOpt = true;
    } else if (seenOpt) {
      return null;
    }
  }
  const typeArgs = checker.getTypeArguments(t) || [];
  if (typeArgs.length !== elementFlags.length) return null;
  const labels = target.labeledElementDeclarations || [];
  const elems = [];
  for (let idx = 0; idx < elementFlags.length; idx++) {
    const lbl = labels[idx];
    const rawName = lbl && lbl.name && ts.isIdentifier(lbl.name) ? lbl.name.text : null;
    elems.push({
      name: rawName,
      optional: Boolean(elementFlags[idx] & optFlag),
      type: typeArgs[idx],
    });
  }
  return elems;
}

function resolveFixedTupleRestElements(pType, enclosingNode) {
  if (!pType || isErrorType(pType)) return null;
  let resolved = pType;
  for (let d = 0; d < 3 && resolved && (resolved.flags & ts.TypeFlags.Conditional); d++) {
    const next = checker.getBaseConstraintOfType(resolved);
    if (!next || next === resolved || isErrorType(next)) break;
    resolved = next;
  }
  const direct = inspectFixedTupleType(resolved);
  if (direct !== null) {
    return direct;
  }
  if (!resolved || !resolved.isUnion || !resolved.isUnion()) {
    return null;
  }
  const nonNeverArms = resolved.types.filter((a) => !(a.flags & ts.TypeFlags.Never));
  if (nonNeverArms.length < 2) return null;
  const armTuples = [];
  for (const arm of nonNeverArms) {
    const parsed = inspectFixedTupleType(arm);
    if (parsed === null) return null;
    armTuples.push(parsed);
  }
  const arity = armTuples[0].length;
  if (!armTuples.every((t) => t.length === arity)) return null;
  const merged = [];
  let seenOpt = false;
  for (let k = 0; k < arity; k++) {
    let baseRendered = null;
    let chosenLabel = null;
    let requiredArmType = null;
    let allOptional = true;
    for (const arm of armTuples) {
      const elem = arm[k];
      if (!chosenLabel && elem.name) {
        chosenLabel = elem.name;
      }
      if (!elem.optional) {
        allOptional = false;
        if (!requiredArmType) requiredArmType = elem.type;
      }
      const coreType = stripUndefinedFromTsType(elem.type);
      const rendered = typeToCleanString(coreType, enclosingNode, { isOptionalProp: true });
      if (baseRendered === null) {
        baseRendered = rendered;
      } else if (baseRendered !== rendered) {
        return null;
      }
    }
    const isOpt = seenOpt || allOptional;
    if (isOpt) seenOpt = true;
    merged.push({
      name: chosenLabel,
      optional: isOpt,
      type: !isOpt && requiredArmType ? requiredArmType : stripUndefinedFromTsType(armTuples[0][k].type),
    });
  }
  return merged;
}

function signatureHasExpandableTupleRest(sig, enclosingNode) {
  const params = sig && sig.getParameters ? sig.getParameters() : [];
  if (params.length === 0) return false;
  const decl = sig.getDeclaration && sig.getDeclaration();
  const declParams = decl && decl.parameters ? decl.parameters : [];
  const lastIdx = params.length - 1;
  const lastDecl = declParams[lastIdx];
  if (!lastDecl || !lastDecl.dotDotDotToken) return false;
  const pType = checker.getTypeOfSymbolAtLocation(
    params[lastIdx],
    lastDecl || enclosingNode || sourceFile
  );
  return resolveFixedTupleRestElements(pType, lastDecl || enclosingNode || sourceFile) !== null;
}

function formatSignatureParams(sig, enclosingNode) {
  const params = sig.getParameters();
  const decl = sig.getDeclaration();
  const declParams = decl && decl.parameters ? decl.parameters : [];
  const out = [];
  const usedNames = new Set();
  const allocateParamName = (candidate, fallbackIdx) => {
    const base = candidate && isValidIdent(candidate) ? candidate : `arg${fallbackIdx}`;
    if (!usedNames.has(base)) {
      usedNames.add(base);
      return base;
    }
    let n = 2;
    while (usedNames.has(`${base}${n}`)) {
      n++;
    }
    const unique = `${base}${n}`;
    usedNames.add(unique);
    return unique;
  };
  for (let i = 0; i < params.length; i++) {
    const p = params[i];
    const pDecl = declParams[i];
    const isRest = Boolean(pDecl && pDecl.dotDotDotToken);
    const isOpt = Boolean((p.flags & ts.SymbolFlags.Optional) || (pDecl && pDecl.questionToken));
    const pType = checker.getTypeOfSymbolAtLocation(p, pDecl || enclosingNode || sourceFile);
    if (isRest && i === params.length - 1) {
      const tupleElems = resolveFixedTupleRestElements(pType, pDecl || enclosingNode || sourceFile);
      if (tupleElems !== null) {
        for (let j = 0; j < tupleElems.length; j++) {
          const elem = tupleElems[j];
          const elemType = elem.optional ? stripUndefinedFromTsType(elem.type) : elem.type;
          const elemTyStr = typeToCleanString(elemType, pDecl || enclosingNode || sourceFile, {
            isOptionalProp: elem.optional,
          });
          const safeName = allocateParamName(elem.name, i + j);
          out.push(`${safeName}${elem.optional ? "?" : ""}: ${elemTyStr}`);
        }
        continue;
      }
    }
    let tyStr = typeToCleanString(pType, pDecl || enclosingNode, {
      typeNode: pDecl && pDecl.type ? pDecl.type : undefined,
      isOptionalProp: isOpt,
    });
    const safeName = allocateParamName(p.getName(), i);
    out.push(`${isRest ? "..." : ""}${safeName}${!isRest && isOpt ? "?" : ""}: ${tyStr}`);
  }
  return out.join(", ");
}

function extractFiniteLiteralSet(t) {
  if (!t || isErrorType(t)) return null;
  const arms = t.flags & ts.TypeFlags.Union ? t.types : [t];
  const keys = new Set();
  for (const arm of arms) {
    if (arm.flags & (ts.TypeFlags.Null | ts.TypeFlags.Undefined | ts.TypeFlags.Never)) {
      continue;
    }
    if (arm.isStringLiteral && arm.isStringLiteral()) {
      keys.add(`s:${arm.value}`);
    } else if (arm.isNumberLiteral && arm.isNumberLiteral()) {
      keys.add(`n:${arm.value}`);
    } else if (arm.flags & ts.TypeFlags.BooleanLiteral) {
      keys.add(`b:${arm.intrinsicName || ""}`);
    } else {
      return null;
    }
  }
  return keys.size >= 1 && keys.size <= 32 ? keys : null;
}

function extractDefaultedLiteralUnionTypeParams(sig) {
  const decl = sig && sig.getDeclaration && sig.getDeclaration();
  if (!decl || !decl.typeParameters || decl.typeParameters.length === 0) {
    return { keptTypeParams: decl && decl.typeParameters, defaultedDiscriminants: [] };
  }
  const keptTypeParams = [];
  const defaultedDiscriminants = [];
  for (const tp of decl.typeParameters) {
    if (tp.default && tp.constraint) {
      const ct = checker.getTypeFromTypeNode(tp.constraint);
      const lits = extractFiniteLiteralSet(ct);
      if (lits && lits.size >= 2) {
        defaultedDiscriminants.push(lits);
        continue;
      }
    }
    keptTypeParams.push(tp);
  }
  return { keptTypeParams, defaultedDiscriminants };
}

function isObjectUnionArms(t) {
  if (!t || !(t.flags & ts.TypeFlags.Union)) return null;
  const arms = [];
  for (const arm of t.types) {
    if (arm.flags & (ts.TypeFlags.Null | ts.TypeFlags.Undefined | ts.TypeFlags.Never)) {
      continue;
    }
    const props = checker.getPropertiesOfType(arm);
    if (!props || props.length === 0) return null;
    arms.push(arm);
  }
  return arms.length >= 2 ? arms : null;
}

function formatReactPropEntry(propName, propType, isOpt, decl, enclosingNode) {
  if (reactFlag && propName === "children" && isReactNodeOrRenderFnUnion(propType)) {
    sawReactImport = true;
    return `${formatPropName(propName)}${isOpt ? "?" : ""}: React.ReactNode`;
  }
  const knownLits = [];
  const tyStr = typeToCleanString(propType, decl || enclosingNode, {
    typeNode: decl && decl.type ? decl.type : undefined,
    isOptionalProp: isOpt,
    knownLiteralsOut: knownLits,
  });
  const docPrefix =
    knownLits.length > 0
      ? `/** Known values: ${knownLits.map((s) => `\`${JSON.stringify(s)}\``).join(" | ")} (or any string) */ `
      : "";
  return `${docPrefix}${formatPropName(propName)}${isOpt ? "?" : ""}: ${tyStr}`;
}

function splitTopLevelUnion(typeStr) {
  const parts = [];
  let angleDepth = 0;
  let parenDepth = 0;
  let braceDepth = 0;
  let bracketDepth = 0;
  let quote = null;
  let start = 0;
  let inTopLevelArrowReturn = false;

  for (let i = 0; i < typeStr.length; i++) {
    const ch = typeStr[i];
    if (quote) {
      if (ch === "\\") {
        i++;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "=" && typeStr[i + 1] === ">") {
      if (angleDepth === 0 && parenDepth === 0 && braceDepth === 0 && bracketDepth === 0) {
        // In TypeScript grammar `=>` binds looser than `|`: `() => A | B` is `() => (A | B)`.
        inTopLevelArrowReturn = true;
      }
      i++;
      continue;
    }
    if (ch === "<") angleDepth++;
    else if (ch === ">" && angleDepth > 0) angleDepth--;
    else if (ch === "(") parenDepth++;
    else if (ch === ")" && parenDepth > 0) parenDepth--;
    else if (ch === "{") braceDepth++;
    else if (ch === "}" && braceDepth > 0) braceDepth--;
    else if (ch === "[") bracketDepth++;
    else if (ch === "]" && bracketDepth > 0) bracketDepth--;
    else if (
      ch === "|" &&
      !inTopLevelArrowReturn &&
      angleDepth === 0 &&
      parenDepth === 0 &&
      braceDepth === 0 &&
      bracketDepth === 0
    ) {
      parts.push(typeStr.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(typeStr.slice(start));
  return parts;
}

function hasTopLevelArrow(typeStr) {
  let angleDepth = 0;
  let parenDepth = 0;
  let braceDepth = 0;
  let bracketDepth = 0;
  let quote = null;
  for (let i = 0; i < typeStr.length; i++) {
    const ch = typeStr[i];
    if (quote) {
      if (ch === "\\") i++;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      continue;
    }
    if (ch === "=" && typeStr[i + 1] === ">") {
      if (angleDepth === 0 && parenDepth === 0 && braceDepth === 0 && bracketDepth === 0) {
        return true;
      }
      i++;
      continue;
    }
    if (ch === "<") angleDepth++;
    else if (ch === ">" && angleDepth > 0) angleDepth--;
    else if (ch === "(") parenDepth++;
    else if (ch === ")" && parenDepth > 0) parenDepth--;
    else if (ch === "{") braceDepth++;
    else if (ch === "}" && braceDepth > 0) braceDepth--;
    else if (ch === "[") bracketDepth++;
    else if (ch === "]" && bracketDepth > 0) bracketDepth--;
  }
  return false;
}

function emitMergedUnionPropsInline(arms, enclosingNode, defaultedDiscriminants) {
  const allArmProps = [];
  for (const arm of arms) {
    allArmProps.push(...checker.getPropertiesOfType(arm));
  }
  const domBase = detectReactDomBaseFromProps(allArmProps);

  // Merge properties across every union arm so arm-specific props survive (as optional)
  // instead of being dropped by `checker.getPropertiesOfType(union)`.
  const merged = new Map();
  const totalArms = arms.length;
  for (const arm of arms) {
    const seenInArm = new Set();
    for (const prop of checker.getPropertiesOfType(arm)) {
      const propName = prop.getName();
      if (propName === "key" || propName.startsWith("__@")) continue;
      if (!seenInArm.add(propName)) continue;
      const decl = (prop.getDeclarations() || [])[0];
      const propType = checker.getTypeOfSymbolAtLocation(prop, decl || enclosingNode || sourceFile);
      if (domBase && isRedundantDomProp(prop, propName, domBase, propType)) {
        continue;
      }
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
      const isOpt = Boolean(prop.flags & ts.SymbolFlags.Optional);
      let entry = merged.get(propName);
      if (!entry) {
        entry = { requiredCount: 0, types: [], decl };
        merged.set(propName, entry);
      }
      if (!isOpt) entry.requiredCount++;
      entry.types.push({ propType, decl });
    }
  }

  const ownLines = [];
  for (const [propName, entry] of merged) {
    let isOpt = entry.requiredCount < totalArms;

    // If every arm has a literal type for this property and the combined set is a finite literal
    // union covered by a defaulted generic discriminant (`<V extends U = D>`), mark optional.
    const combinedLits = new Set();
    let allLits = entry.types.length > 0;
    for (const item of entry.types) {
      const lits = extractFiniteLiteralSet(item.propType);
      if (!lits) {
        allLits = false;
        break;
      }
      for (const k of lits) combinedLits.add(k);
    }
    if (!isOpt && allLits && combinedLits.size >= 2 && defaultedDiscriminants.length > 0) {
      for (const disc of defaultedDiscriminants) {
        let subset = true;
        for (const k of combinedLits) {
          if (!disc.has(k)) {
            subset = false;
            break;
          }
        }
        if (subset) {
          isOpt = true;
          break;
        }
      }
    }

    if (entry.types.length === 1) {
      ownLines.push(
        formatReactPropEntry(propName, entry.types[0].propType, isOpt, entry.types[0].decl, enclosingNode)
      );
      continue;
    }

    if (
      reactFlag &&
      propName === "children" &&
      entry.types.some((item) => isReactNodeOrRenderFnUnion(item.propType))
    ) {
      sawReactImport = true;
      ownLines.push(`${formatPropName(propName)}${isOpt ? "?" : ""}: React.ReactNode`);
      continue;
    }

    const renderedParts = [];
    const seenParts = new Set();
    const knownLits = [];
    for (const item of entry.types) {
      const rendered = typeToCleanString(item.propType, item.decl || enclosingNode, {
        isOptionalProp: isOpt,
        knownLiteralsOut: knownLits,
      });
      for (const piece of splitTopLevelUnion(rendered)) {
        const trimmed = piece.trim();
        if (!trimmed || (isOpt && trimmed === "undefined")) continue;
        if (!seenParts.has(trimmed)) {
          seenParts.add(trimmed);
          renderedParts.push(trimmed);
        }
      }
    }
    const tyStr =
      renderedParts.length === 0
        ? "unknown"
        : renderedParts.length === 1
          ? renderedParts[0]
          : renderedParts
              .map((part) => (hasTopLevelArrow(part) ? `(${part})` : part))
              .join(" | ");
    const docPrefix =
      knownLits.length > 0
        ? `/** Known values: ${[...new Set(knownLits)].map((s) => `\`${JSON.stringify(s)}\``).join(" | ")} (or any string) */ `
        : "";
    ownLines.push(`${docPrefix}${formatPropName(propName)}${isOpt ? "?" : ""}: ${tyStr}`);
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

function emitPropsTypeInline(propsType, enclosingNode, defaultedDiscriminants = []) {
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

  // Expand discriminated / conditional object unions across ALL arms (including generic
  // conditional props like `TextFieldProps<Variant>` via `checker.getBaseConstraintOfType`).
  let unionArms = isObjectUnionArms(effectiveType);
  if (!unionArms && checker.getBaseConstraintOfType) {
    const bc = checker.getBaseConstraintOfType(effectiveType);
    if (bc && !isErrorType(bc)) {
      unionArms = isObjectUnionArms(bc);
    }
  }
  if (unionArms) {
    return emitMergedUnionPropsInline(unionArms, enclosingNode, defaultedDiscriminants);
  }

  const props = checker.getPropertiesOfType(effectiveType);
  if (!props || props.length === 0) {
    return typeToCleanString(propsType, enclosingNode);
  }
  const domBase = detectReactDomBaseFromProps(props);
  const ownLines = [];
  for (const prop of props) {
    const propName = prop.getName();
    if (propName === "key" || propName.startsWith("__@")) continue;
    const decl = (prop.getDeclarations() || [])[0];
    const propType = checker.getTypeOfSymbolAtLocation(prop, decl || enclosingNode || sourceFile);
    if (domBase && isRedundantDomProp(prop, propName, domBase, propType)) {
      continue;
    }
    const isOpt = Boolean(prop.flags & ts.SymbolFlags.Optional);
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
    ownLines.push(formatReactPropEntry(propName, propType, isOpt, decl, enclosingNode));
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

function formatReactSigParts(sig, enclosingNode) {
  const decl = sig.getDeclaration();
  const { keptTypeParams, defaultedDiscriminants } = extractDefaultedLiteralUnionTypeParams(sig);
  const nonThis = sig.getParameters().filter((p) => p.getName() !== "this");
  let propsExpr = null;
  if (nonThis.length === 1) {
    const pSym = nonThis[0];
    const pDecl = (pSym.getDeclarations() || [])[0];
    const pType = checker.getTypeOfSymbolAtLocation(
      pSym,
      pDecl || decl || enclosingNode || sourceFile
    );
    propsExpr = emitPropsTypeInline(
      pType,
      pDecl || decl || enclosingNode,
      defaultedDiscriminants
    );
  }
  const tps =
    defaultedDiscriminants.length > 0
      ? formatTypeParams(keptTypeParams)
      : decl && decl.typeParameters
        ? formatTypeParams(decl.typeParameters)
        : "";
  return { tps, propsExpr };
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
      const { tps, propsExpr } = formatReactSigParts(reactSigs[0], enclosingNode);
      if (propsExpr === null) {
        primaryExpr = tps ? `(${tps}() => React.JSX.Element)` : "React.FC<{}>";
      } else {
        primaryExpr = tps
          ? `(${tps}(props: ${propsExpr}) => React.JSX.Element)`
          : `React.FC<${propsExpr}>`;
      }
    } else {
      const overloadExprs = reactSigs.map((sig) => {
        const { tps, propsExpr } = formatReactSigParts(sig, enclosingNode);
        if (propsExpr === null) return `(${tps}() => React.JSX.Element)`;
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

function isGlobalThisType(t) {
  if (!t) return false;
  const sym = t.getSymbol && t.getSymbol();
  if (!sym) return false;
  if (sym.getName() === "globalThis") return true;
  const decls = sym.getDeclarations() || [];
  return decls.length > 0 && decls.every((d) => ts.isSourceFile(d) && isStdLibFile(d.fileName));
}

function typeContainsGlobalThis(t) {
  if (!t) return false;
  if (isGlobalThisType(t)) return true;
  if (t.isIntersection && t.isIntersection()) {
    return (t.types || []).some((arm) => isGlobalThisType(arm));
  }
  return false;
}

function isWindowGlobalIntersection(t) {
  if (!t || !t.isIntersection || !t.isIntersection()) return false;
  let sawWindow = false;
  let sawGlobal = false;
  for (const arm of t.types || []) {
    if (isGlobalThisType(arm)) {
      sawGlobal = true;
    } else if (isStdLibDeclaredType(arm)) {
      const armSym = arm.getSymbol && derefAlias(arm.getSymbol());
      if (armSym && armSym.getName() === "Window") {
        sawWindow = true;
      } else {
        return false;
      }
    } else {
      return false;
    }
  }
  return sawWindow && sawGlobal;
}

function isStdLibElidableProperty(
  propSym,
  propName,
  preservedBasePropNames,
  extendsEventLike,
  preserveAllEventMembers = false
) {
  if (!isStdLibProperty(propSym)) return false;
  if (preservedBasePropNames.has(propName)) return true;
  if (extendsEventLike && !preserveAllEventMembers) {
    return !EVENT_ESSENTIAL_MEMBERS.has(propName);
  }
  const stdDecls = (propSym.getDeclarations() || []).filter((d) => {
    const sf = d.getSourceFile();
    return Boolean(sf && isStdLibFile(sf.fileName));
  });
  if (stdDecls.length === 0) return false;
  return stdDecls.every((d) => {
    let cur = d.parent;
    let insideTypeContainer = false;
    while (cur) {
      if (ts.isTypeLiteralNode(cur)) {
        insideTypeContainer = true;
      }
      if ((ts.isInterfaceDeclaration(cur) || ts.isClassDeclaration(cur)) && cur.name) {
        insideTypeContainer = true;
        const ownerName = cur.name.text;
        if (GIANT_STDLIB_PROTOTYPES.has(ownerName)) return true;
        if (EVENT_STDLIB_BASES.has(ownerName)) {
          if (preserveAllEventMembers) return false;
          return !EVENT_ESSENTIAL_MEMBERS.has(propName);
        }
        if (!useMiresWeb && PRESERVED_STDLIB_HERITAGE_BASES.has(ownerName)) {
          const sym = checker.getSymbolAtLocation(cur.name);
          const ownerType = sym && checker.getDeclaredTypeOfSymbol(sym);
          if (ownerType && checker.getPropertiesOfType(ownerType).length > 30) {
            return true;
          }
        }
      }
      cur = cur.parent;
    }
    // Top-level declarations directly in `lib.*.d.ts` (e.g. `declare var HTMLDivElement`,
    // `declare function setTimeout`, `declare namespace Intl`) only appear as object properties
    // on `typeof globalThis`; elide them so `Window & typeof globalThis` never copies the DOM.
    return !insideTypeContainer;
  });
}

function isSyntheticGlobalThisProp(propSym, propName) {
  if (propName !== "globalThis" && propName !== "undefined") return false;
  const decls = propSym.getDeclarations() || [];
  return decls.length === 0;
}

function getEmittableAliasProperties(typeObj) {
  if (!typeObj || isErrorType(typeObj)) return [];
  const emptyPreserved = new Set();
  const hasGlobalThis = typeContainsGlobalThis(typeObj);
  return checker
    .getPropertiesOfType(typeObj)
    .filter(
      (p) =>
        !p.getName().startsWith("__@") &&
        !(hasGlobalThis && isSyntheticGlobalThisProp(p, p.getName())) &&
        !isStdLibElidableProperty(p, p.getName(), emptyPreserved, false)
    );
}

function emitCustomEventInterface(out, doc, indent, exportKw, name, tps, detailTy) {
  if (useMiresWeb) {
    out.push(
      `${doc}${indent}${exportKw}interface ${name}${tps} extends Event {\n${indent}    readonly detail: ${detailTy};\n${indent}}\n\n`
    );
  } else {
    out.push(
      `${doc}${indent}${exportKw}interface ${name}${tps} {\n` +
        `${indent}    readonly detail: ${detailTy};\n` +
        `${indent}    readonly type: string;\n` +
        `${indent}    readonly target: EventTarget | null;\n` +
        `${indent}    readonly currentTarget: EventTarget | null;\n` +
        `${indent}    readonly defaultPrevented: boolean;\n` +
        `${indent}    readonly timeStamp: number;\n` +
        `${indent}    preventDefault(): void;\n` +
        `${indent}    stopPropagation(): void;\n` +
        `${indent}}\n\n`
    );
  }
}

function emitInterfaceFromType(
  out,
  exportKw,
  name,
  typeParamDecls,
  typeObj,
  doc,
  indent,
  ifaceDecl,
  enclosingDecl
) {
  const ctxNode = ifaceDecl || enclosingDecl || sourceFile;
  const props = checker.getPropertiesOfType(typeObj);
  const domBase = reactFlag ? detectReactDomBaseFromProps(props) : null;
  const hasCssBase = !domBase && detectCssPropertiesBase(props);
  const tps = formatTypeParams(typeParamDecls);
  const preservedBases = [];
  const preservedBasePropNames = new Set();
  const elidableStdLibBases = [];
  let extendsCustomEvent = false;
  let extendsUnpreservedEvent = false;
  let preserveAllEventMembers = false;
  if (ifaceDecl && ifaceDecl.heritageClauses) {
    for (const hc of ifaceDecl.heritageClauses) {
      if (hc.token !== ts.SyntaxKind.ExtendsKeyword) continue;
      for (const expr of hc.types) {
        const baseType = checker.getTypeAtLocation(expr);
        const baseSym = baseType && baseType.getSymbol ? derefAlias(baseType.getSymbol()) : null;
        if (!baseSym) continue;
        if (isCustomEventType(baseType)) {
          extendsCustomEvent = true;
          if (useMiresWeb) {
            if (!preservedBases.includes("Event")) preservedBases.push("Event");
            for (const bp of checker.getPropertiesOfType(baseType)) {
              if (bp.getName() !== "detail") {
                preservedBasePropNames.add(bp.getName());
              }
            }
          } else {
            extendsUnpreservedEvent = true;
            preserveAllEventMembers = true;
          }
          continue;
        }
        if (isStdLibDeclaredType(baseType)) {
          const stdName = baseSym.getName();
          if (stdName === "Promise" || stdName === "PromiseLike") {
            const renderedPromise = typeToCleanString(baseType, expr);
            if (!preservedBases.includes(renderedPromise)) {
              preservedBases.push(renderedPromise);
            }
            for (const bp of checker.getPropertiesOfType(baseType)) {
              preservedBasePropNames.add(bp.getName());
            }
          } else if (useMiresWeb && PRESERVED_STDLIB_HERITAGE_BASES.has(stdName)) {
            if (!preservedBases.includes(stdName)) {
              preservedBases.push(stdName);
            }
            for (const bp of checker.getPropertiesOfType(baseType)) {
              preservedBasePropNames.add(bp.getName());
            }
          } else if (EVENT_STDLIB_BASES.has(stdName)) {
            extendsUnpreservedEvent = true;
            preserveAllEventMembers = true;
          } else if (
            !useMiresWeb &&
            !CORE_JS_META_PROTOTYPES.has(stdName) &&
            !elidableStdLibBases.includes(stdName)
          ) {
            elidableStdLibBases.push(stdName);
          }
          continue;
        }
        const baseName = useExportedType(baseSym);
        if (!baseName || baseName === name) continue;
        preservedBases.push(typeToCleanString(baseType, expr));
        for (const bp of checker.getPropertiesOfType(baseType)) {
          preservedBasePropNames.add(bp.getName());
        }
      }
    }
  }
  // Preserve `Promise<T>` / `PromiseLike<T>` (and `--use-mires-web` heritage bases) from
  // intersection type aliases like `type ResponsePromise = Promise<Response> & { json(): ... }`.
  if (!ifaceDecl && typeObj && typeObj.isIntersection && typeObj.isIntersection()) {
    for (const arm of typeObj.types || []) {
      if (!isStdLibDeclaredType(arm)) continue;
      const armSym = arm.getSymbol ? derefAlias(arm.getSymbol()) : null;
      if (!armSym) continue;
      const stdName = armSym.getName();
      if (stdName === "Promise" || stdName === "PromiseLike") {
        const renderedPromise = typeToCleanString(arm, ctxNode);
        if (!preservedBases.includes(renderedPromise)) {
          preservedBases.push(renderedPromise);
        }
        for (const bp of checker.getPropertiesOfType(arm)) {
          preservedBasePropNames.add(bp.getName());
        }
      } else if (useMiresWeb && PRESERVED_STDLIB_HERITAGE_BASES.has(stdName)) {
        if (!preservedBases.includes(stdName)) {
          preservedBases.push(stdName);
        }
        for (const bp of checker.getPropertiesOfType(arm)) {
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
  if (hasCssBase && reactFlag) {
    allBases.push("React.CSSProperties");
    sawReactImport = true;
  }

  const memberLines = [];
  const ownCallSigs = typeObj.getCallSignatures ? typeObj.getCallSignatures() : [];
  for (const sig of ownCallSigs) {
    const sDecl = sig.getDeclaration && sig.getDeclaration();
    const mTps = formatCallSigTypeParams(sig);
    const paramsStr = formatSignatureParams(sig, sDecl || ifaceDecl || sourceFile);
    const retStr = formatCallSigReturn(sig, ifaceDecl);
    memberLines.push(`${indent}    ${mTps}(${paramsStr}): ${retStr};\n`);
  }
  const hasGlobalThis = typeContainsGlobalThis(typeObj);
  let elidedStdLibCount = 0;
  for (const prop of props) {
    const propName = prop.getName();
    if (propName.startsWith("__@")) continue;
    if (hasGlobalThis && isSyntheticGlobalThisProp(prop, propName)) continue;
    const propDecls = prop.getDeclarations() || [];
    const decl = propDecls[0];
    const propType = checker.getTypeOfSymbolAtLocation(prop, decl || sourceFile);
    if (domBase && isRedundantDomProp(prop, propName, domBase, propType)) {
      continue;
    }
    if (hasCssBase && isRedundantCssProp(prop, propName)) continue;
    if (
      isStdLibElidableProperty(
        prop,
        propName,
        preservedBasePropNames,
        extendsUnpreservedEvent,
        preserveAllEventMembers
      ) &&
      !(extendsCustomEvent && propName === "detail")
    ) {
      if (!preservedBasePropNames.has(propName)) {
        elidedStdLibCount++;
      }
      continue;
    }
    if (
      preservedBasePropNames.has(propName) &&
      (!decl || !ifaceDecl || decl.parent !== ifaceDecl)
    ) {
      continue;
    }
    const isOpt = Boolean(prop.flags & ts.SymbolFlags.Optional);
    const isMethodDecl = propDecls.some(
      (d) => ts.isMethodSignature(d) || ts.isMethodDeclaration(d)
    );
    if (!isOpt && isMethodDecl && isValidIdent(propName) && propType && !isErrorType(propType)) {
      const propCallSigs = propType.getCallSignatures ? propType.getCallSignatures() : [];
      const propCtorSigs = propType.getConstructSignatures
        ? propType.getConstructSignatures()
        : [];
      if (propCallSigs.length > 0 && propCtorSigs.length === 0) {
        const propDoc = formatDocComment(prop, `${indent}    `);
        for (let i = 0; i < propCallSigs.length; i++) {
          const sig = propCallSigs[i];
          const sDecl = sig.getDeclaration && sig.getDeclaration();
          const mTps = formatCallSigTypeParams(sig);
          const paramsStr = formatSignatureParams(sig, sDecl || decl || sourceFile);
          const retStr = formatCallSigReturn(sig, decl);
          memberLines.push(
            `${i === 0 ? propDoc : ""}${indent}    ${propName}${mTps}(${paramsStr}): ${retStr};\n`
          );
        }
        continue;
      }
    }
    const isReadonly = Boolean(
      decl &&
        decl.modifiers &&
        decl.modifiers.some((m) => m.kind === ts.SyntaxKind.ReadonlyKeyword)
    );
    let tyStr;
    const extraDocLines = [];
    if (reactFlag && propName === "children" && isReactNodeOrRenderFnUnion(propType)) {
      sawReactImport = true;
      tyStr = "React.ReactNode";
    } else {
      const knownLits = [];
      tyStr = typeToCleanString(propType, decl || sourceFile, {
        typeNode: decl && decl.type ? decl.type : undefined,
        isOptionalProp: isOpt,
        knownLiteralsOut: knownLits,
      });
      if (knownLits.length > 0) {
        extraDocLines.push(
          `Known values: ${knownLits.map((s) => `\`${JSON.stringify(s)}\``).join(" | ")} (or any string)`
        );
      }
    }
    const propDoc = formatDocComment(prop, `${indent}    `, extraDocLines);
    memberLines.push(
      `${propDoc}${indent}    ${isReadonly ? "readonly " : ""}${formatPropName(propName)}${isOpt ? "?" : ""}: ${tyStr};\n`
    );
  }
  // Emit index signatures (string/number)
  const strIdx = checker.getIndexTypeOfType(typeObj, ts.IndexKind.String);
  if (strIdx && !isErrorType(strIdx)) {
    memberLines.push(`${indent}    [key: string]: ${typeToCleanString(strIdx, sourceFile)};\n`);
  }
  const numIdx = checker.getIndexTypeOfType(typeObj, ts.IndexKind.Number);
  if (numIdx && !isErrorType(numIdx)) {
    memberLines.push(`${indent}    [index: number]: ${typeToCleanString(numIdx, sourceFile)};\n`);
  }

  // Collapse pure `csstype` property-bag interfaces with zero own properties directly to a
  // `React.CSSProperties` (or `Record<string, unknown>`) alias.
  if (hasCssBase && memberLines.length === 0 && preservedBases.length === 0) {
    if (reactFlag) {
      sawReactImport = true;
      out.push(`${doc}${indent}${exportKw}type ${name}${tps} = React.CSSProperties;\n\n`);
    } else {
      out.push(`${doc}${indent}${exportKw}type ${name}${tps} = Record<string, unknown>;\n\n`);
    }
    return;
  }

  if (elidedStdLibCount > 0 && elidableStdLibBases.length > 0) {
    const baseList = elidableStdLibBases.map((b) => `\`${b}\``).join(", ");
    addTscWarning(
      name,
      `interface \`${name}\`: elided ${elidedStdLibCount} inherited DOM members from ${baseList}; pass \`--use-mires-web\` for typed Web DOM heritage`
    );
  }

  const extClause = allBases.length > 0 ? ` extends ${allBases.join(", ")}` : "";
  out.push(`${doc}${indent}${exportKw}interface ${name}${tps}${extClause} {\n`);
  out.push(...memberLines);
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

function emitHybridCallableConst(
  out,
  exportKw,
  declName,
  varType,
  doc,
  indent,
  isDefault,
  memberFilter,
  declNode,
  depth = 0,
  visitedTypes = new Set()
) {
  if (!varType || isErrorType(varType)) return false;
  const callSigs = varType.getCallSignatures ? varType.getCallSignatures() : [];
  const ctorSigs = varType.getConstructSignatures ? varType.getConstructSignatures() : [];
  if (callSigs.length === 0 || ctorSigs.length > 0) return false;
  const ownProps = getOwnNonStdLibProperties(varType);
  if (ownProps.length === 0) return false;
  const varSym = varType.getSymbol ? varType.getSymbol() : null;
  if (visitedTypes.has(varType) || (varSym && visitedTypes.has(varSym))) return false;
  const nextVisited = new Set(visitedTypes);
  nextVisited.add(varType);
  if (varSym) nextVisited.add(varSym);

  const fnDeclKw = depth === 0 ? `${exportKw}declare ` : exportKw;
  if (!memberFilter) {
    for (let i = 0; i < callSigs.length; i++) {
      const sig = callSigs[i];
      const sDecl = sig.getDeclaration && sig.getDeclaration();
      const mTps = formatCallSigTypeParams(sig);
      const paramsStr = formatSignatureParams(sig, sDecl || declNode || sourceFile);
      const retStr = formatCallSigReturn(sig, declNode);
      out.push(
        `${i === 0 ? doc : ""}${indent}${fnDeclKw}function ${declName}${mTps}(${paramsStr}): ${retStr};\n`
      );
    }
    out.push("\n");
  }

  const nsBody = [];
  const childIndent = `${indent}    `;
  for (const prop of ownProps) {
    const pName = prop.getName();
    if (!isValidIdent(pName)) continue;
    const step = nextMemberFilter(memberFilter, pName);
    if (!step.matched) continue;
    const pDecls = prop.getDeclarations() || [];
    const pDecl = pDecls[0];
    const pType = checker.getTypeOfSymbolAtLocation(prop, pDecl || declNode || sourceFile);
    if (!pType || isErrorType(pType)) continue;
    const pDoc = formatDocComment(prop, childIndent);
    const pCallSigs = pType.getCallSignatures ? pType.getCallSignatures() : [];
    const pCtorSigs = pType.getConstructSignatures ? pType.getConstructSignatures() : [];
    const pOwnProps = pCallSigs.length > 0 ? getOwnNonStdLibProperties(pType) : [];
    const pSym = pType.getSymbol ? pType.getSymbol() : null;
    const pVisited = nextVisited.has(pType) || (pSym && nextVisited.has(pSym));
    if (pCallSigs.length > 0 && pCtorSigs.length === 0 && pOwnProps.length === 0) {
      for (let i = 0; i < pCallSigs.length; i++) {
        const sig = pCallSigs[i];
        const sDecl = sig.getDeclaration && sig.getDeclaration();
        const mTps = formatCallSigTypeParams(sig);
        const paramsStr = formatSignatureParams(sig, sDecl || pDecl || declNode || sourceFile);
        const retStr = formatCallSigReturn(sig, pDecl || declNode);
        nsBody.push(
          `${i === 0 ? pDoc : ""}${childIndent}export function ${pName}${mTps}(${paramsStr}): ${retStr};\n`
        );
      }
    } else if (
      pCallSigs.length > 0 &&
      pCtorSigs.length === 0 &&
      pOwnProps.length > 0 &&
      !pVisited &&
      depth < 2 &&
      pOwnProps.length <= 32
    ) {
      emitHybridCallableConst(
        nsBody,
        "export ",
        pName,
        pType,
        pDoc,
        childIndent,
        false,
        step.childFilter,
        pDecl || declNode,
        depth + 1,
        nextVisited
      );
    } else if (!step.childFilter) {
      const tyStr = typeToCleanString(pType, pDecl || declNode || sourceFile, {
        typeNode: pDecl && pDecl.type ? pDecl.type : undefined,
      });
      nsBody.push(`${pDoc}${childIndent}export const ${pName}: ${tyStr};\n`);
    }
  }

  if (nsBody.length > 0) {
    out.push(`${indent}${fnDeclKw}namespace ${declName} {\n`);
    out.push(...nsBody);
    out.push(`${indent}}\n\n`);
  }
  if (isDefault && (!memberFilter || nsBody.length > 0)) {
    out.push(`${indent}export default ${declName};\n\n`);
  }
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
  const isDefault = isDefaultExportName(exportName);
  const declIdent = decls.find((d) => d.name && ts.isIdentifier(d.name))?.name.text;
  const declName = isDefault
    ? isUsableDefaultIdent(target.getName())
      ? target.getName()
      : isUsableDefaultIdent(declIdent)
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
  const hasMergedType =
    Boolean(flags & (ts.SymbolFlags.Interface | ts.SymbolFlags.TypeAlias)) &&
    !emittedTypeNames.has(emitKey);
  const hasMergedNamespace = Boolean(
    flags & (ts.SymbolFlags.NamespaceModule | ts.SymbolFlags.ValueModule)
  );
  let emittedAny = false;
  const finishDefault = () => {
    if (isDefault && emittedAny) {
      out.push(`${indent}export default ${declName};\n\n`);
    }
  };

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
      emittedAny = true;
      if (!hasMergedNamespace) {
        finishDefault();
        return;
      }
    }
  }

  // Class
  if (flags & ts.SymbolFlags.Class) {
    if (emitClassDecl(out, exportKw, declName, target, isExported, indent)) {
      emittedAny = true;
      if (!hasMergedNamespace) {
        finishDefault();
        return;
      }
    }
  }

  // Function (including function-declared React components with expanded props / compound members)
  if ((isExported || !hasMergedType) && (flags & ts.SymbolFlags.Function)) {
    const fnDecl = decls.find((d) => ts.isFunctionDeclaration(d)) || decls[0] || sourceFile;
    const fnType = checker.getTypeOfSymbolAtLocation(target, fnDecl);
    if (isErrorType(fnType)) {
      console.error(`Could not resolve type of function ${declName}.`);
      sawBrokenExport = true;
      return;
    }
    let handledFn = false;
    if (reactFlag && (/^[A-Z]/.test(declName) || isDefault)) {
      const inspected = inspectReactComponentType(fnType, fnDecl, 0, memberFilter);
      if (memberFilter) {
        if (inspected && inspected.subParts.length > 0) {
          out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${inspected.expr};\n\n`);
          emittedAny = true;
        }
        handledFn = true;
      } else if (inspected) {
        if (inspected.subParts.length > 0) {
          out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${inspected.expr};\n\n`);
          emittedAny = true;
          handledFn = true;
        } else if (inspected.reactSigs && inspected.reactSigs.length > 0) {
          for (const sig of inspected.reactSigs) {
            const { tps, propsExpr } = formatReactSigParts(sig, fnDecl);
            const paramsStr = propsExpr !== null ? `props: ${propsExpr}` : "";
            out.push(
              `${doc}${indent}${exportKw}declare function ${declName}${tps}(${paramsStr}): React.JSX.Element;\n`
            );
          }
          out.push("\n");
          emittedAny = true;
          handledFn = true;
        }
      }
    }
    if (!handledFn && !memberFilter) {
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
        out.push(
          `${doc}${indent}${exportKw}declare function ${declName}${tps}(${params}): ${ret};\n`
        );
      }
      out.push("\n");
      emittedAny = true;
    }
    if (!hasMergedType && !hasMergedNamespace) {
      finishDefault();
      return;
    }
  }

  // Variable / Constant / Re-exported Method or Property (including React FC / ForwardRef /
  // Compound / OverridableComponent, and CJS-instance method re-exports like `import { chunk } from "lodash"`).
  if (
    !emittedAny &&
    (isExported || !hasMergedType) &&
    (flags &
      (ts.SymbolFlags.Variable |
        ts.SymbolFlags.BlockScopedVariable |
        ts.SymbolFlags.Method |
        ts.SymbolFlags.Property))
  ) {
    const varDecl = decls.find((d) => ts.isVariableDeclaration(d)) || decls[0] || sourceFile;
    const varType = checker.getTypeOfSymbolAtLocation(target, varDecl);
    if (isErrorType(varType)) {
      console.error(`Could not resolve type of variable ${declName}.`);
      sawBrokenExport = true;
      return;
    }
    let handledVar = false;
    let handledAsReactComponent = false;
    if (reactFlag) {
      const reactExpr = emitReactComponentTypeExpr(varType, varDecl, 0, memberFilter);
      if (reactExpr) {
        out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${reactExpr};\n\n`);
        emittedAny = true;
        handledVar = true;
        handledAsReactComponent = true;
      }
    }
    if (
      !handledVar &&
      emitHybridCallableConst(
        out,
        exportKw,
        declName,
        varType,
        doc,
        indent,
        false,
        memberFilter,
        varDecl,
        0
      )
    ) {
      emittedAny = true;
      handledVar = true;
    }
    // Promote pure-function `const` exports (`callSigs > 0`, no constructors, no own properties,
    // e.g. `export declare const chunk: <T>(...) => ...`) to `declare function` declarations so
    // generic parameters and overloads lower to direct callable Rust functions.
    if (!handledVar && !memberFilter && isExported) {
      const callSigs = varType.getCallSignatures ? varType.getCallSignatures() : [];
      const ctorSigs = varType.getConstructSignatures ? varType.getConstructSignatures() : [];
      const ownProps = callSigs.length > 0 ? getOwnNonStdLibProperties(varType) : [];
      if (callSigs.length > 0 && ctorSigs.length === 0 && ownProps.length === 0) {
        for (let i = 0; i < callSigs.length; i++) {
          const sig = callSigs[i];
          const sDecl = sig.getDeclaration && sig.getDeclaration();
          const mTps = formatCallSigTypeParams(sig);
          const paramsStr = formatSignatureParams(sig, sDecl || varDecl || sourceFile);
          const retStr = formatCallSigReturn(sig, varDecl);
          out.push(
            `${i === 0 ? doc : ""}${indent}${exportKw}declare function ${declName}${mTps}(${paramsStr}): ${retStr};\n`
          );
        }
        out.push("\n");
        emittedAny = true;
        handledVar = true;
      }
    }
    if (!handledVar && !memberFilter) {
      const tyStr =
        varType.flags & ts.TypeFlags.UniqueESSymbol
          ? "unique symbol"
          : typeToCleanString(varType, varDecl);
      out.push(`${doc}${indent}${exportKw}declare const ${declName}: ${tyStr};\n\n`);
      emittedAny = true;
    }
    const skipRedundantReactAlias =
      handledAsReactComponent &&
      hasMergedType &&
      Boolean(flags & ts.SymbolFlags.TypeAlias) &&
      !(flags & ts.SymbolFlags.Interface) &&
      Boolean(extractReactComponentCall(checker.getDeclaredTypeOfSymbol(target)));
    if ((!hasMergedType || skipRedundantReactAlias) && !hasMergedNamespace) {
      finishDefault();
      return;
    }
    if (skipRedundantReactAlias) {
      emittedTypeNames.add(emitKey);
    }
  }

  // Interface
  if ((flags & ts.SymbolFlags.Interface) && !emittedTypeNames.has(emitKey)) {
    emittedTypeNames.add(emitKey);
    const ifaceDecl = decls.find((d) => ts.isInterfaceDeclaration(d));
    const ifaceType = checker.getDeclaredTypeOfSymbol(target);
    if (isErrorType(ifaceType)) {
      sawBrokenExport = true;
      return;
    }
    const callSigs = ifaceType.getCallSignatures();
    const ownProps = getOwnNonStdLibProperties(ifaceType);
    const hasIndex =
      Boolean(checker.getIndexTypeOfType(ifaceType, ts.IndexKind.String)) ||
      Boolean(checker.getIndexTypeOfType(ifaceType, ts.IndexKind.Number));
    if (callSigs.length === 1 && ownProps.length === 0 && !hasIndex) {
      const sig = callSigs[0];
      const sDecl = sig.getDeclaration();
      const tps = ifaceDecl && ifaceDecl.typeParameters ? formatTypeParams(ifaceDecl.typeParameters) : "";
      const mTps = formatCallSigTypeParams(sig);
      const ret = formatCallSigReturn(sig, ifaceDecl);
      out.push(
        `${doc}${indent}${exportKw}type ${declName}${tps} = ${mTps}(${formatSignatureParams(sig, sDecl || ifaceDecl || sourceFile)}) => ${ret};\n\n`
      );
    } else {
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
    }
    emittedAny = true;
    if (!hasMergedNamespace) {
      finishDefault();
      return;
    }
  }

  // Type Alias (expands Omit/Pick/Partial/Required/infer/conditional/mapped/discriminated unions!)
  if ((flags & ts.SymbolFlags.TypeAlias) && !emittedTypeNames.has(emitKey)) {
    emittedTypeNames.add(emitKey);
    const aliasDecl = decls.find((d) => ts.isTypeAliasDeclaration(d));
    const aliasType = checker.getDeclaredTypeOfSymbol(target);
    if (isErrorType(aliasType)) {
      sawBrokenExport = true;
      return;
    }
    const tps = aliasDecl && aliasDecl.typeParameters ? formatTypeParams(aliasDecl.typeParameters) : "";

    let emittedAlias = false;

    // Keep string-literal unions as `export type Name = "a" | "b";` for typed Rust enums,
    // and normalize open string unions `'a' | 'b' | (string & {})` to `string` with doc comment.
    const strUnionInfo = classifyStringLiteralUnion(aliasType);
    if (
      strUnionInfo &&
      (!aliasDecl || !aliasDecl.typeParameters || aliasDecl.typeParameters.length === 0)
    ) {
      if (strUnionInfo.isOpenString) {
        const extraDoc = `Known values: ${strUnionInfo.lits.map((s) => `\`${JSON.stringify(s)}\``).join(" | ")} (or any string)`;
        const fullDoc = formatDocComment(target, indent, [extraDoc]);
        const parts = ["string"];
        if (strUnionInfo.hasNull) parts.push("null");
        out.push(`${fullDoc}${indent}${exportKw}type ${declName} = ${parts.join(" | ")};\n\n`);
        emittedAlias = true;
      } else if (strUnionInfo.lits.length >= 2) {
        const parts = strUnionInfo.lits.map((s) => JSON.stringify(s));
        if (strUnionInfo.hasNullish) parts.push("null");
        out.push(`${doc}${indent}${exportKw}type ${declName} = ${parts.join(" | ")};\n\n`);
        emittedAlias = true;
      }
    }

    // Never flatten branded primitives (`string & { __brand: ... }`, `String`), `CustomEvent<D>`,
    // or stdlib built-in prototype types (`Date`, `Blob`, `File`, `Set`, `Map`, `URL`, `Error`, ...).
    if (!emittedAlias) {
      const brandedPrim = isBrandedPrimitiveType(aliasType);
      if (brandedPrim) {
        out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = ${brandedPrim};\n\n`);
        emittedAlias = true;
      }
    }
    if (!emittedAlias && isCustomEventType(aliasType)) {
      const ceArgs = getTypeArguments(aliasType);
      const detailTy =
        ceArgs && ceArgs.length > 0
          ? typeToCleanString(ceArgs[0], aliasDecl || sourceFile)
          : "unknown";
      emitCustomEventInterface(out, doc, indent, exportKw, declName, tps, detailTy);
      emittedAlias = true;
    }
    if (!emittedAlias && isWindowGlobalIntersection(aliasType)) {
      out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = Window;\n\n`);
      emittedAlias = true;
    }
    if (!emittedAlias && isStdLibDeclaredType(aliasType)) {
      const tyStr = typeToCleanString(aliasType, aliasDecl || sourceFile, { inTypeAlias: true });
      out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = ${tyStr};\n\n`);
      emittedAlias = true;
    }
    if (!emittedAlias && isDirectCssPropertiesType(aliasType)) {
      if (reactFlag) {
        sawReactImport = true;
        out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = React.CSSProperties;\n\n`);
      } else {
        out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = Record<string, unknown>;\n\n`);
      }
      emittedAlias = true;
    }

    // Preserve React exotic/component aliases (`React.ForwardRefExoticComponent<P>`,
    // `React.NamedExoticComponent<P>`, `React.MemoExoticComponent<T>`, `React.ComponentType<P>`)
    // instead of flattening their internal `$$typeof` / call signature members into an interface.
    if (!emittedAlias) {
      const rhsReactRef =
        aliasDecl &&
        aliasDecl.type &&
        ts.isTypeReferenceNode(aliasDecl.type) &&
        (() => {
          const refSym = derefAlias(checker.getSymbolAtLocation(aliasDecl.type.typeName));
          if (!refSym) return false;
          const n = refSym.getName();
          const rDecls = refSym.getDeclarations() || [];
          return (
            (REACT_TYPE_NAMES.has(n) ||
              REACT_GENERIC_ARG_PRESERVE_NAMES.has(n) ||
              REACT_DOM_ATTR_INTERFACES.has(n)) &&
            rDecls.some((d) => isReactTypeFile(d.getSourceFile().fileName))
          );
        })();
      if (getReactTypeAndArgs(aliasType, true) || rhsReactRef) {
        const tyStr = typeToCleanString(aliasType, aliasDecl || sourceFile, { inTypeAlias: true });
        out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = ${tyStr};\n\n`);
        emittedAlias = true;
      }
    }

    // Flatten concrete object/utility/intersection/mapped/discriminated-union/hybrid-callable aliases into interfaces!
    if (!emittedAlias) {
      const props = getEmittableAliasProperties(aliasType);
      const callSigs = aliasType.getCallSignatures ? aliasType.getCallSignatures() : [];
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
      const isPrimOrTupleOrArray =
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
        checker.isTupleType(aliasType);

      if (!isPrimOrTupleOrArray && (props.length > 0 || callSigs.length > 1)) {
        emitInterfaceFromType(
          out,
          exportKw,
          declName,
          aliasDecl ? aliasDecl.typeParameters : undefined,
          aliasType,
          doc,
          indent,
          undefined,
          aliasDecl
        );
      } else if (
        !isPrimOrTupleOrArray &&
        props.length === 0 &&
        callSigs.length === 1 &&
        signatureHasExpandableTupleRest(callSigs[0], aliasDecl || sourceFile)
      ) {
        const sig = callSigs[0];
        const sDecl = sig.getDeclaration && sig.getDeclaration();
        const mTps = formatCallSigTypeParams(sig);
        const paramsStr = formatSignatureParams(sig, sDecl || aliasDecl || sourceFile);
        const retStr = typeToCleanString(sig.getReturnType(), aliasDecl || sourceFile);
        out.push(
          `${doc}${indent}${exportKw}type ${declName}${tps} = ${mTps}(${paramsStr}) => ${retStr};\n\n`
        );
      } else {
        const tyStr = typeToCleanString(aliasType, aliasDecl || sourceFile, { inTypeAlias: true });
        out.push(`${doc}${indent}${exportKw}type ${declName}${tps} = ${tyStr};\n\n`);
      }
    }

    emittedAny = true;
    if (!hasMergedNamespace) {
      finishDefault();
      return;
    }
  }

  // Namespace
  if (hasMergedNamespace && !activeScopeSymbols.has(target)) {
    const nsExports = checker.getExportsOfModule(target);
    if (nsExports && nsExports.length > 0) {
      const childScope = scopePrefix ? `${scopePrefix}.${declName}` : declName;
      const nsBody = [];
      activeScopeSymbols.add(target);
      try {
        const usableChildren = nsExports.filter((child) => {
          const cName = child.getName();
          if (cName === "export=" || cName === "prototype") return false;
          const cTarget = derefAlias(child);
          if (cTarget === target || activeScopeSymbols.has(cTarget)) return false;
          return true;
        });
        if (memberFilter) {
          const emittedChildren = new Set();
          for (const child of usableChildren) {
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
            for (const child of usableChildren) {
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
          for (const child of usableChildren) {
            emitSymbol(nsBody, child.getName(), child, true, `${indent}    `, null, childScope);
          }
        }
      } finally {
        activeScopeSymbols.delete(target);
      }
      if (nsBody.length > 0) {
        const nsDoc = emittedAny ? "" : doc;
        out.push(`${nsDoc}${indent}${exportKw}declare namespace ${declName} {\n`);
        out.push(...nsBody);
        out.push(`${indent}}\n\n`);
        emittedAny = true;
      }
    }
  }
  finishDefault();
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
  if (isDefaultExportName(expName)) {
    keys.push("default");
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
    if (!res.memberFilter) {
      const target = derefAlias(exp);
      const expName = exp.getName();
      const declName = isDefaultExportName(expName)
        ? target && isUsableDefaultIdent(target.getName())
          ? target.getName()
          : "DefaultExport"
        : expName;
      if (target && isValidIdent(declName) && !selectedTopLevelSymbols.has(target)) {
        selectedTopLevelSymbols.set(target, declName);
      }
    }
    continue;
  }
  const target = derefAlias(exp);
  if (target?.flags & (ts.SymbolFlags.NamespaceModule | ts.SymbolFlags.ValueModule)) {
    deferredNamespaces.push(exp);
  }
}
for (const exp of exportsToResolve) {
  registerExportedNominalSymbol(exp.getName(), exp);
  const target = derefAlias(exp);
  const expName = exp.getName();
  const declName = isDefaultExportName(expName)
    ? target && isUsableDefaultIdent(target.getName())
      ? target.getName()
      : "DefaultExport"
    : expName;
  if (isValidIdent(declName)) {
    allocatedTopLevelNames.add(declName);
    if (target && !topLevelExportedSymbols.has(target)) {
      topLevelExportedSymbols.set(target, declName);
    }
  }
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
    if (!emittedSupportSymbols.has(next.sym) && !emittedNames.has(next.name)) {
      emittedSupportSymbols.add(next.sym);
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

if (sawCustomEventRef && !emittedNames.has("CustomEvent")) {
  emittedNames.add("CustomEvent");
  emitCustomEventInterface(supportChunks, "", "", "", "CustomEvent", "<T = unknown>", "T");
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
for (const w of tscWarnings) {
  process.stderr.write(`MIRES_TSC_WARN:${w.owner}\t${w.message}\n`);
}
process.stdout.write(output);
