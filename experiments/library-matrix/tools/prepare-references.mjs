import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import commonjs from '@rollup/plugin-commonjs'

const { values: { library: only } } = parseArgs({ options: { library: { type: 'string' } } })
const { libraries } = JSON.parse(readFileSync(new URL('../matrix.json', import.meta.url), 'utf8'))
if (only && !Object.hasOwn(libraries, only)) throw Error('Unknown library: ' + only)

if (!only || only === 'acorn') {
  await import('../libraries/acorn/corpus/make.mjs')
  await import('../libraries/acorn/prepare.mjs')
}
if (!only || only === 'excalidraw') await import('../libraries/excalidraw/prepare.mjs')

// These two npm releases publish only CommonJS/UMD. Put an ESM loading facade
// beside each installed source, so Node and WebDriver execute identical bytes.
// Both the source and the facade are included in the harness's package digest.
for (const [name, entry] of [['lz-string','libs/lz-string.js'], ['jmespath','jmespath.js']]) {
  if (only && only !== name) continue
  const dir = new URL('../node_modules/' + name + '/', import.meta.url)
  const source = readFileSync(new URL(entry,dir),'utf8')
  const facade = 'const module = { exports: {} };\n(function(module, exports, define) {\n' +
    source + '\n})(module, module.exports, undefined);\nexport default module.exports;\n'
  writeFileSync(new URL('matrix-entry.mjs',dir),facade)
}

// Workbox publishes production bundles for importScripts. Load the exact bundles
// in dependency order in a private module namespace. FetchEvent is a native
// global in a service worker. The page driver uses Workbox's {event,request}
// overload, which still checks instanceof FetchEvent before reading its options.
if (!only || only === 'workbox') {
  const names = ['core', 'routing', 'strategies', 'precaching']
  const root = new URL('../node_modules/', import.meta.url)
  let code = 'const workbox = {};\nconst scope = {workbox};\nconst FetchEvent = globalThis.FetchEvent ?? class FetchEvent {};\n'
  for (const name of names) {
    const pkg = 'workbox-' + name
    const source = readFileSync(new URL(pkg + '/build/' + pkg + '.prod.js', root), 'utf8')
    code += '(function(){\n' + source + '\n}).call(scope);\n'
  }
  writeFileSync(new URL('workbox-precaching/matrix-entry.mjs', root), code + 'export default workbox;\n')
}

// One production React for every lane of the React libraries (matrix-react.json): the pinned
// CommonJS files of react, scheduler and react-dom, evaluated in a private module scope. The JS
// reference and all ports bundle this same module; `matrix/<specifier>.mjs` are the ESM views of
// it that bundlers alias `react`, `react/jsx-runtime`, `react-dom/client`, ... to.
const { mkdirSync, rmSync } = await import('node:fs')
const { createRequire } = await import('node:module')
const { fileURLToPath } = await import('node:url')
const { dirname, relative } = await import('node:path')
const modulesRoot = new URL('../node_modules/', import.meta.url)
if (!only || only === 'react-pilot') {
  const files = {
    react: 'react/cjs/react.production.js',
    'react/jsx-runtime': 'react/cjs/react-jsx-runtime.production.js',
    'react/compiler-runtime': 'react/cjs/react-compiler-runtime.production.js',
    scheduler: 'scheduler/cjs/scheduler.production.js',
    'react-dom': 'react-dom/cjs/react-dom.production.js',
    'react-dom/client': 'react-dom/cjs/react-dom-client.production.js',
  }
  let code = 'const definitions = {\n'
  for (const [name, file] of Object.entries(files)) {
    code += JSON.stringify(name) + ': function (module, exports, require) {\n' + readFileSync(new URL(file, modulesRoot), 'utf8') + '\n},\n'
  }
  code += `};
const cache = {};
const process = { env: { NODE_ENV: 'production' } };
function load(name) {
  if (!cache[name]) { cache[name] = { exports: {} }; definitions[name](cache[name], cache[name].exports, load); }
  return cache[name].exports;
}
export const React = load('react');
export const JsxRuntime = load('react/jsx-runtime');
export const CompilerRuntime = load('react/compiler-runtime');
export const ReactDOM = load('react-dom');
export const ReactDOMClient = load('react-dom/client');
`
  writeFileSync(new URL('react-dom/matrix-entry.mjs', modulesRoot), code)
  const { React, JsxRuntime, CompilerRuntime, ReactDOM, ReactDOMClient } = await import(new URL('react-dom/matrix-entry.mjs', modulesRoot).href)
  const views = { react: ['React', React], 'react/jsx-runtime': ['JsxRuntime', JsxRuntime], 'react/compiler-runtime': ['CompilerRuntime', CompilerRuntime],
    'react-dom': ['ReactDOM', ReactDOM], 'react-dom/client': ['ReactDOMClient', ReactDOMClient] }
  const dir = new URL('react-dom/matrix/', modulesRoot)
  rmSync(dir, { recursive: true, force: true })
  mkdirSync(dir, { recursive: true })
  for (const [name, [binding, value]] of Object.entries(views)) {
    writeFileSync(new URL(name.replace('/', '--') + '.mjs', dir),
      `import { ${binding} as M } from '../matrix-entry.mjs'\nexport default M\n` +
      Object.keys(value).filter(k => /^[A-Za-z_$][\w$]*$/.test(k) && k !== 'default').map(k => `export const ${k} = M.${k}\n`).join(''))
  }
}

// Packages whose published ES modules use bare imports, which a browser page cannot load without
// an import map: bundle the pinned release, unminified and otherwise unchanged. React itself stays
// a relative import of the shared module above.
{
  const root = createRequire(new URL('../../../package.json', import.meta.url))
  const { rollup } = root('rollup')
  const { nodeResolve } = root('@rollup/plugin-node-resolve')
  const reactViews = fileURLToPath(new URL('react-dom/matrix/', modulesRoot))
  const bundles = {
    rbush: 'rbush', 'd3-force': 'd3-force', yjs: 'yjs', '@tanstack/table-core': '@tanstack/table-core',
    '@tanstack/react-table': '@tanstack/react-table', '@tanstack/react-virtual': '@tanstack/react-virtual', '@xyflow/react': '@xyflow/react',
    '@xyflow/system': '@xyflow/system',
  }
  // Explicit entry points select a subset of exports or include multiple packages.
  const entries = new Map()
  for (const [id, library] of Object.entries(libraries)) {
    const entry = new URL(`../libraries/${id}/entry.mjs`, import.meta.url)
    if (!existsSync(entry)) continue
    const pkg = library.npm.package
    entries.set(pkg, fileURLToPath(entry))
  }
  const cjs = file => readFileSync(new URL('use-sync-external-store/cjs/' + file, modulesRoot), 'utf8')
  const withSelector = `import React from 'react';
const shim = { exports: {} };
(function (module, exports, require) {\n${cjs('use-sync-external-store-shim.production.js')}\n})(shim, shim.exports, () => React);
const selector = { exports: {} };
(function (module, exports, require) {\n${cjs('use-sync-external-store-shim/with-selector.production.js')}\n})(selector, selector.exports, name => (name === 'react' ? React : shim.exports));
export const useSyncExternalStoreWithSelector = selector.exports.useSyncExternalStoreWithSelector;
export default selector.exports;
`
  for (const pkg of [...Object.keys(bundles), ...entries.keys()]) {
    const specifier = bundles[pkg]
    if (only && libraries[only].npm?.package !== pkg) continue
    const output = fileURLToPath(new URL(pkg + '/matrix-entry.mjs', modulesRoot))
    const bundle = await rollup({
      input: entries.get(pkg) ?? 'matrix-entry', onwarn(w) { if (!['CIRCULAR_DEPENDENCY', 'THIS_IS_UNDEFINED', 'MODULE_LEVEL_DIRECTIVE'].includes(w.code)) throw Error(pkg + ': ' + w.message) },
      plugins: [{
        name: 'matrix-entry',
        resolveId(id) {
          if (id === 'matrix-entry') return id
          // Under React 19 this polyfill's `c` is React's own useMemoCache entry.
          if (id === 'react-compiler-runtime') id = 'react/compiler-runtime'
          if (/^react(-dom)?(\/|$)/.test(id)) return { id: reactViews + id.replace('/', '--') + '.mjs', external: true }
          return null
        },
        load: id => (id === 'matrix-entry' ? `export * from ${JSON.stringify(specifier)}\n` +
          (pkg === 'rbush' ? `export { default } from ${JSON.stringify(specifier)}\n` : '') +
          (pkg === '@tanstack/table-core' ? `export * from ${JSON.stringify(specifier + '/store-reactivity-bindings')}\n` : '') : null),
        // use-sync-external-store ships only CommonJS; load its production files as they are.
        transform(code, id) {
          if (/use-sync-external-store\/shim\/with-selector\.js$/.test(id)) return { code: withSelector, map: null }
          return code.includes('process.env.NODE_ENV') ? { code: code.replaceAll('process.env.NODE_ENV', '"production"'), map: null } : null
        },
      }, nodeResolve({ browser: true, exportConditions: ['browser', 'import', 'module', 'default'], rootDir: fileURLToPath(new URL('..', import.meta.url)), modulePaths: [fileURLToPath(modulesRoot)] }),
      entries.has(pkg) && commonjs()],
    })
    await bundle.write({ file: output, format: 'es', sourcemap: false, inlineDynamicImports: entries.has(pkg),
      paths: id => (id.startsWith(reactViews) ? relative(dirname(output), id).replaceAll('\\', '/') : id) })
    await bundle.close()
    if (pkg === 'prosemirror-transform') {
      const { matched } = await import('../libraries/prosemirror/prepare.mjs')
      writeFileSync(new URL(pkg + '/matrix-restricted.mjs', modulesRoot), matched(readFileSync(output, 'utf8')))
    }
  }
}
