// Extracts the transitive subset of runtime/shim.js a compiled program reaches.
//
//   node scripts/minimal-shim.mjs [--module] <shim.js> <out.js> <program.js>...
//
// The backend writes `__rt.<name>` at every runtime call site. This script starts with those
// names, follows the `__rt` references in their shim definitions, and publishes only the closed
// set. A missing definition is an error here instead of a TypeError in a browser.

import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { entryResources, readArtifactManifest, sha256 } from "./artifact-manifest.mjs";

/**
 * Every member the shim installs, as the statement that installs it.
 *
 * @param {string} source
 * @returns {Map<string, string>}
 */
export function shimMembers(source) {
  const lines = source.split("\n");
  const members = new Map();

  // The opening object literal is split into assignments so one log helper does not keep all six.
  const open = lines.findIndex((line) => line.startsWith("globalThis.__rt = {"));
  if (open === -1) throw new Error("the shim does not open with `globalThis.__rt = {`");
  let close = open;
  while (close < lines.length && lines[close] !== "};") close += 1;
  if (close === lines.length) throw new Error("the shim's opening object literal is not closed");

  let entry = null;
  const flush = () => {
    if (entry === null) return;
    const body = entry.body.join("\n").replace(/,\s*$/, "");
    members.set(entry.name, `globalThis.__rt.${entry.name} = ${body};`);
    entry = null;
  };
  for (let index = open + 1; index < close; index += 1) {
    const line = lines[index];
    const start = /^ {2}([A-Za-z_$][A-Za-z0-9_$]*):\s*(.*)$/.exec(line);
    if (start) {
      flush();
      entry = { name: start[1], body: [start[2]] };
    } else if (entry !== null && !/^ *\/\//.test(line)) {
      entry.body.push(line);
    }
  }
  flush();

  // Every later member is one top-level assignment, ending immediately before the next one's
  // leading documentation. runtime/shim.js deliberately keeps this rigid shape.
  const starts = [];
  for (let index = close + 1; index < lines.length; index += 1) {
    const match = /^globalThis\.__rt\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=/.exec(lines[index]);
    if (match) starts.push({ line: index, name: match[1] });
  }
  for (let index = 0; index < starts.length; index += 1) {
    const from = starts[index].line;
    let to = (index + 1 < starts.length ? starts[index + 1].line : lines.length) - 1;
    while (to > from && (lines[to].trim() === "" || lines[to].startsWith("//"))) to -= 1;
    members.set(starts[index].name, lines.slice(from, to + 1).join("\n"));
  }
  return members;
}

const REGEX_AFTER_KEYWORDS = new Set([
  "return",
  "case",
  "throw",
  "delete",
  "void",
  "typeof",
  "yield",
  "await",
  "in",
  "instanceof",
  "of",
  "new",
  "else",
  "do",
  "export",
  "default",
]);
const CONTROL_PAREN_KEYWORDS = new Set(["if", "while", "for", "with"]);

function isIdentStart(code) {
  return (
    (code >= 65 && code <= 90) ||
    (code >= 97 && code <= 122) ||
    code === 95 ||
    code === 36
  );
}

function isIdentContinue(code) {
  return isIdentStart(code) || (code >= 48 && code <= 57);
}

function isAsciiDigit(code) {
  return code >= 48 && code <= 57;
}

function isAsciiAlpha(code) {
  return (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isAsciiWhitespace(code) {
  return code === 32 || code === 9 || code === 10 || code === 13 || code === 11 || code === 12;
}

/**
 * Scans JavaScript source once outside string literals, template literal text, comments, and
 * regular expression literals. Mirrors `jsc-link/src/plan/cost.rs::scan_js`.
 *
 * @param {string} source
 * @param {((name: string, start: number, end: number) => void) | null} onRtMember
 * @param {((ident: string) => void) | null} onIdent
 */
function scanJs(source, onRtMember, onIdent) {
  const RT_NONE = 0;
  const RT_DOT = 1;
  const RT_GLOBAL_THIS = 2;
  const RT_GLOBAL_THIS_DOT = 3;
  const RT_RT = 4;
  const RT_RT_DOT = 5;

  const len = source.length;
  let i = 0;
  let allowRegex = true;
  let prevWasControlKw = false;
  let rtState = RT_NONE;
  let rtStart = 0;
  const parenStack = [];
  // `true` = `${` template interpolation, `false` = ordinary `{`.
  const braceStack = [];
  let inTemplate = false;

  while (i < len) {
    if (inTemplate) {
      const code = source.charCodeAt(i);
      if (code === 92 /* \ */) {
        i = Math.min(i + 2, len);
      } else if (code === 96 /* ` */) {
        i += 1;
        inTemplate = false;
        allowRegex = false;
        prevWasControlKw = false;
        rtState = RT_NONE;
      } else if (code === 36 /* $ */ && i + 1 < len && source.charCodeAt(i + 1) === 123 /* { */) {
        i += 2;
        inTemplate = false;
        braceStack.push(true);
        allowRegex = true;
        prevWasControlKw = false;
        rtState = RT_NONE;
      } else {
        i += 1;
      }
      continue;
    }

    const code = source.charCodeAt(i);

    if (isAsciiWhitespace(code)) {
      i += 1;
      continue;
    }

    // Comments, regex literals, or division operator.
    if (code === 47 /* / */) {
      if (i + 1 < len && source.charCodeAt(i + 1) === 47 /* / */) {
        i += 2;
        while (i < len) {
          const c = source.charCodeAt(i);
          if (c === 10 || c === 13 || c === 0x2028 || c === 0x2029) break;
          i += 1;
        }
        continue;
      }
      if (i + 1 < len && source.charCodeAt(i + 1) === 42 /* * */) {
        i += 2;
        while (i + 1 < len && !(source.charCodeAt(i) === 42 && source.charCodeAt(i + 1) === 47)) {
          i += 1;
        }
        i = i + 1 < len ? i + 2 : len;
        continue;
      }
      if (allowRegex) {
        i += 1;
        let inClass = false;
        while (i < len) {
          const c = source.charCodeAt(i);
          if (c === 10 || c === 13) break;
          if (c === 92 /* \ */) {
            if (i + 1 < len) {
              const next = source.charCodeAt(i + 1);
              if (next !== 10 && next !== 13) i += 2;
              else i += 1;
            } else {
              i += 1;
            }
          } else if (inClass) {
            if (c === 93 /* ] */) inClass = false;
            i += 1;
          } else if (c === 91 /* [ */) {
            inClass = true;
            i += 1;
          } else if (c === 47 /* / */) {
            i += 1;
            break;
          } else {
            i += 1;
          }
        }
        while (i < len && isAsciiAlpha(source.charCodeAt(i))) i += 1;
        allowRegex = false;
        prevWasControlKw = false;
        rtState = RT_NONE;
        continue;
      }
      i += i + 1 < len && source.charCodeAt(i + 1) === 61 /* = */ ? 2 : 1;
      allowRegex = true;
      prevWasControlKw = false;
      rtState = RT_NONE;
      continue;
    }

    // Single- or double-quoted string literal.
    if (code === 39 /* ' */ || code === 34 /* " */) {
      const quote = code;
      i += 1;
      while (i < len) {
        const c = source.charCodeAt(i);
        if (c === 92 /* \ */) {
          i = Math.min(i + 2, len);
        } else if (c === quote) {
          i += 1;
          break;
        } else {
          i += 1;
        }
      }
      allowRegex = false;
      prevWasControlKw = false;
      rtState = RT_NONE;
      continue;
    }

    // Template literal start.
    if (code === 96 /* ` */) {
      i += 1;
      inTemplate = true;
      continue;
    }

    // Numeric literal (including leading-dot decimals like `.5`).
    if (isAsciiDigit(code) || (code === 46 /* . */ && i + 1 < len && isAsciiDigit(source.charCodeAt(i + 1)))) {
      if (code === 48 /* 0 */ && i + 1 < len) {
        const next = source.charCodeAt(i + 1);
        if (next === 120 || next === 88 || next === 98 || next === 66 || next === 111 || next === 79) {
          i += 2;
          while (i < len) {
            const c = source.charCodeAt(i);
            if (isAsciiDigit(c) || isAsciiAlpha(c) || c === 95) i += 1;
            else break;
          }
          allowRegex = false;
          prevWasControlKw = false;
          rtState = RT_NONE;
          continue;
        }
      }
      while (i < len && (isAsciiDigit(source.charCodeAt(i)) || source.charCodeAt(i) === 95)) i += 1;
      if (i < len && source.charCodeAt(i) === 46 /* . */) {
        i += 1;
        while (i < len && (isAsciiDigit(source.charCodeAt(i)) || source.charCodeAt(i) === 95)) i += 1;
      }
      if (i < len && (source.charCodeAt(i) === 101 /* e */ || source.charCodeAt(i) === 69 /* E */)) {
        i += 1;
        if (i < len && (source.charCodeAt(i) === 43 /* + */ || source.charCodeAt(i) === 45 /* - */)) i += 1;
        while (i < len && (isAsciiDigit(source.charCodeAt(i)) || source.charCodeAt(i) === 95)) i += 1;
      }
      if (i < len && source.charCodeAt(i) === 110 /* n */) i += 1;
      allowRegex = false;
      prevWasControlKw = false;
      rtState = RT_NONE;
      continue;
    }

    // Identifier or keyword.
    if (isIdentStart(code)) {
      const start = i;
      i += 1;
      while (i < len && isIdentContinue(source.charCodeAt(i))) i += 1;
      const ident = source.slice(start, i);
      const wasAfterDot =
        rtState === RT_DOT || rtState === RT_GLOBAL_THIS_DOT || rtState === RT_RT_DOT;
      if (rtState === RT_RT_DOT) {
        if (onRtMember !== null) onRtMember(ident, rtStart, i);
        rtState = RT_NONE;
      } else if (rtState === RT_GLOBAL_THIS_DOT && ident === "__rt") {
        rtState = RT_RT;
      } else if (!wasAfterDot) {
        if (onIdent !== null) onIdent(ident);
        if (ident === "globalThis") {
          rtState = RT_GLOBAL_THIS;
          rtStart = start;
        } else if (ident === "__rt") {
          rtState = RT_RT;
          rtStart = start;
        } else {
          rtState = RT_NONE;
        }
      } else {
        rtState = RT_NONE;
      }
      if (wasAfterDot) {
        allowRegex = false;
        prevWasControlKw = false;
      } else {
        prevWasControlKw = CONTROL_PAREN_KEYWORDS.has(ident);
        allowRegex = REGEX_AFTER_KEYWORDS.has(ident);
      }
      continue;
    }

    // Non-ASCII character outside literals/comments (Unicode whitespace or non-ASCII identifier).
    if (code >= 0x80) {
      if (/\s/.test(source[i])) {
        i += 1;
        continue;
      }
      i += 1;
      while (i < len) {
        const c = source.charCodeAt(i);
        if (isIdentContinue(c) || (c >= 0x80 && !/\s/.test(source[i]))) i += 1;
        else break;
      }
      allowRegex = false;
      prevWasControlKw = false;
      rtState = RT_NONE;
      continue;
    }

    // Backslash unicode-escaped identifier outside literals/comments.
    if (code === 92 /* \ */) {
      i += 1;
      while (i < len && isIdentContinue(source.charCodeAt(i))) i += 1;
      allowRegex = false;
      prevWasControlKw = false;
      rtState = RT_NONE;
      continue;
    }

    // Punctuators and operators.
    if (code === 46 /* . */) {
      if (i + 2 < len && source.charCodeAt(i + 1) === 46 && source.charCodeAt(i + 2) === 46) {
        i += 3;
        allowRegex = true;
        rtState = RT_NONE;
      } else {
        i += 1;
        allowRegex = false;
        if (rtState === RT_GLOBAL_THIS) rtState = RT_GLOBAL_THIS_DOT;
        else if (rtState === RT_RT) rtState = RT_RT_DOT;
        else rtState = RT_DOT;
      }
      prevWasControlKw = false;
    } else if (code === 40 /* ( */) {
      i += 1;
      parenStack.push(prevWasControlKw);
      allowRegex = true;
      prevWasControlKw = false;
      rtState = RT_NONE;
    } else if (code === 41 /* ) */) {
      i += 1;
      allowRegex = parenStack.length > 0 ? parenStack.pop() : false;
      prevWasControlKw = false;
      rtState = RT_NONE;
    } else if (code === 91 /* [ */) {
      i += 1;
      allowRegex = true;
      prevWasControlKw = false;
      rtState = RT_NONE;
    } else if (code === 93 /* ] */) {
      i += 1;
      allowRegex = false;
      prevWasControlKw = false;
      rtState = RT_NONE;
    } else if (code === 123 /* { */) {
      i += 1;
      braceStack.push(false);
      allowRegex = true;
      prevWasControlKw = false;
      rtState = RT_NONE;
    } else if (code === 125 /* } */) {
      i += 1;
      if (braceStack.length > 0 && braceStack.pop()) {
        inTemplate = true;
      } else {
        allowRegex = true;
        prevWasControlKw = false;
        rtState = RT_NONE;
      }
    } else if (code === 43 /* + */ || code === 45 /* - */) {
      if (i + 1 < len && source.charCodeAt(i + 1) === code) {
        i += 2;
        allowRegex = false;
      } else {
        i += 1;
        allowRegex = true;
      }
      prevWasControlKw = false;
      rtState = RT_NONE;
    } else {
      i += 1;
      allowRegex = true;
      prevWasControlKw = false;
      rtState = RT_NONE;
    }
  }
}

/**
 * Every runtime member `source` reaches.
 *
 * @param {string} source
 * @returns {Set<string>}
 */
export function referencedMembers(source) {
  const members = new Set();
  scanJs(source, (name) => members.add(name), null);
  return members;
}

/**
 * Builds the smallest closed runtime for `programs`.
 *
 * @param {string[]} programs
 * @param {string} shimSource
 * @param {{module?: boolean, direct?: Iterable<string>}} options
 * @returns {{direct: string[], names: string[], source: string}}
 */
export function minimalShim(programs, shimSource, { module = false, direct: declared } = {}) {
  const members = shimMembers(shimSource);
  // A member's source group can also declare lexical helpers used by another
  // member. Retain the owning group for those references, including cycles.
  const bindings = new Map();
  for (const [name, source] of members) {
    for (const match of source.matchAll(/^(?:const|let|var|function)\s+([A-Za-z_$][A-Za-z0-9_$]*)/gm)) {
      bindings.set(match[1], name);
    }
  }
  const direct = new Set(declared ?? programs.flatMap((program) => [...referencedMembers(program)]));
  const needed = new Set(direct);
  const queue = [...direct];
  const missing = new Set();

  while (queue.length > 0) {
    const name = queue.pop();
    const statement = members.get(name);
    if (statement === undefined) {
      missing.add(name);
      continue;
    }
    const dependencies = new Set();
    scanJs(
      statement,
      (dep) => dependencies.add(dep),
      (ident) => {
        const owner = bindings.get(ident);
        if (owner !== undefined) dependencies.add(owner);
      },
    );
    for (const dependency of dependencies) {
      if (needed.has(dependency)) continue;
      needed.add(dependency);
      queue.push(dependency);
    }
  }
  if (missing.size > 0) {
    throw new Error(`the program reaches missing runtime members: ${[...missing].sort().join(", ")}`);
  }

  const names = [...members.keys()].filter((name) => needed.has(name));
  if (!module) {
    const output = [
      "// The subset of runtime/shim.js this program reaches. Generated; do not edit.",
      "globalThis.__rt = globalThis.__rt || {};",
      ...names.map((name) => members.get(name)),
      "",
    ];
    return { direct: [...direct].sort(), names, source: output.join("\n") };
  }

  // Lexical ESM mode avoids mutating a global `__rt` object so bundlers/minifiers can
  // mangle, inline, and dead-strip helpers. Keep `names` unchanged for manifest checks.
  const elideRc = !needed.has("retype_rc");
  const elideBoxes = !needed.has("box") && !needed.has("tail_ref") && (!needed.has("tail_slice") || elideRc);
  const elideByteViews = !needed.has("_bv_enable");
  const elideElementViews = !needed.has("_element_view");
  const elideFlattenViews = !needed.has("_flatten_view");
  const elideBlocks = !needed.has("_register");
  const errPrefixPattern = /new Error\((\s*)"rustc_codegen_js: /g;
  const statements = names.map((name) => {
    if (elideBoxes && name === "_boxes") return "const $rt__boxes = null;";
    if (elideByteViews && name === "_bv") return "const $rt__bv = null;";
    if (elideElementViews && name === "_element_view_of") return "const $rt__element_view_of = null;";
    if (elideFlattenViews && name === "_flatten_view_of") return "const $rt__flatten_view_of = null;";
    if (elideRc && name === "tail_slice") {
      return "let $rt_tail_slice = (record, key, len) => ({ $b: record[key], $o: 0, $l: len });";
    }
    if (elideRc && name === "tail_slice_raw") {
      return "let $rt_tail_slice_raw = (p, key) => ({ $b: p.$p.$b[p.$p.$o][key], $o: 0, $l: p.$m });";
    }
    if (elideBlocks && name === "_blocks") return "const $rt__blocks = null;";
    if (elideBlocks && name === "_blk_get") return "let $rt__blk_get = () => undefined;";
    let stmt = members.get(name);
    if (elideBoxes && name === "_put") {
      stmt = stmt.replace(
        /\r?\n\s*if\s*\(\s*value\s*!==\s*null\s*&&\s*typeof value\s*===\s*"object"\s*&&[\s\S]*?_boxes\.has\(value\)\s*\)\s*\{\s*[^}]*_boxes\.set\([^;]*\);\s*\}/,
        "",
      );
    }
    stmt = stmt.replace(/^globalThis\.__rt\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=/, "let $rt_$1 =");
    let out = "";
    let last = 0;
    scanJs(
      stmt,
      (refName, start, end) => {
        out += stmt.slice(last, start) + `$rt_${refName}`;
        last = end;
      },
      null,
    );
    return last === 0 ? stmt : out + stmt.slice(last);
  });

  let body = statements.join("\n");
  let errCount = 0;
  for (const _ of body.matchAll(errPrefixPattern)) errCount += 1;

  const output = [
    "// The subset of runtime/shim.js this program reaches. Generated; do not edit.",
  ];
  if (errCount >= 2) {
    body = body.replace(errPrefixPattern, '$rt_err($1"');
    output.push('const $rt_err = (m) => new Error("rustc_codegen_js: " + m);');
  }
  if (body.length > 0) output.push(body);
  output.push(
    names.length > 0
      ? `export {\n${names.map((name) => `  $rt_${name} as ${name},`).join("\n")}\n};`
      : "export {};",
    "",
  );
  return { direct: [...direct].sort(), names, source: output.join("\n") };
}

function main() {
  const args = process.argv.slice(2);
  let module = false;
  let full = false;
  let manifestPath;
  while (args[0]?.startsWith('--')) {
    const option = args.shift();
    if (option === '--module') module = true;
    else if (option === '--full') full = true;
    else if (option === '--manifest') manifestPath = args.shift();
    else throw new Error(`unknown option ${option}`);
  }
  const [shimPath, outPath, ...programPaths] = args;
  if (!shimPath || !outPath || programPaths.length === 0 && !manifestPath) {
    console.error("usage: minimal-shim.mjs [--module] <shim.js> <out.js> <program.js>...");
    process.exit(2);
  }

  try {
    const shimSource = readFileSync(shimPath, "utf8");
    let direct;
    let deployment;
    let providerName;
    const requirements = [];
    if (manifestPath) {
      if (programPaths.length) throw new Error('manifest mode takes its programs from the entry graph');
      const { manifest, directory, contents } = readArtifactManifest(manifestPath);
      deployment = manifest;
      direct = new Set();
      mkdirSync(path.dirname(outPath), { recursive: true });
      const outputIdentity = existsSync(outPath) ? realpathSync(outPath)
        : path.join(realpathSync(path.dirname(outPath)), path.basename(outPath));
      providerName = path.relative(directory, outputIdentity).split(path.sep).join('/');
      if (!providerName || providerName.split('/').some(part => !part || part === '.' || part === '..')
        || path.isAbsolute(providerName) || providerName.includes('\\')) {
        throw new Error('runtime output must be inside the artifact package');
      }
      if (manifest.artifacts[providerName] && manifest.artifacts[providerName].kind !== 'runtime') {
        throw new Error('runtime output collides with a compiler artifact');
      }
      for (const name of entryResources(manifest)) {
        const artifact = manifest.artifacts[name];
        if (artifact.kind !== 'program') continue;
        const runtime = artifact.runtime;
        const observed = [...referencedMembers(contents.get(name))].sort();
        const declared = runtime ? [...runtime.direct, ...runtime.external].sort() : [];
        if (JSON.stringify(observed) !== JSON.stringify(declared)) {
          throw new Error(`${name}: runtime members disagree with linker manifest`);
        }
        if (!runtime) continue;
        if (runtime.source_sha256 !== sha256(shimSource)) throw new Error('canonical runtime source differs from compiler manifest');
        if (module !== (runtime.module != null)) throw new Error(`${name}: runtime module mode disagrees with manifest`);
        if (module && runtime.external.length) {
          throw new Error(`${name}: canonical runtime cannot supply external host members (${runtime.external.join(', ')}); use an application provider with shim(false)`);
        }
        const canonical = shimMembers(shimSource);
        if (runtime.external.some(member => canonical.has(member))) {
          throw new Error(`${name}: canonical runtime helper declared as external`);
        }
        if (module && (!runtime.module.startsWith('./')
          || path.resolve(directory, runtime.module) !== outputIdentity)) {
          throw new Error(`${name}: output does not supply declared runtime ${runtime.module}`);
        }
        const closure = minimalShim([], shimSource, { direct: runtime.direct }).names.sort();
        if (JSON.stringify(closure) !== JSON.stringify(runtime.closure)) throw new Error(`${name}: runtime closure differs from manifest`);
        runtime.direct.forEach(member => direct.add(member));
        requirements.push(artifact);
      }
    }
    if (full) direct = shimMembers(shimSource).keys();
    const result = minimalShim(
      programPaths.map((program) => readFileSync(program, "utf8")),
      shimSource,
      { module, direct },
    );
    mkdirSync(path.dirname(outPath), { recursive: true });
    writeFileSync(outPath, result.source);
    if (deployment) {
      for (const artifact of requirements) {
        artifact.runtime.artifact = providerName;
        if (artifact.runtime.module != null) artifact.imports[artifact.runtime.module] = providerName;
      }
      deployment.artifacts[providerName] = {
        kind: 'runtime', bytes: Buffer.byteLength(result.source), sha256: sha256(result.source),
        imports: {}, source_map: null, declarations: null, runtime: null,
        items: [], exports: module ? [...result.names].sort() : [],
      };
      writeFileSync(manifestPath, `${JSON.stringify(deployment, null, 2)}\n`);
      readArtifactManifest(manifestPath);
    }
    console.log(
      `minimal-shim: ${result.names.length} members (${result.direct.length} direct) -> ${outPath}`,
    );
  } catch (error) {
    console.error(`minimal-shim: ${error.message}`);
    process.exit(1);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
