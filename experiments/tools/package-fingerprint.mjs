import { writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { rollup } from 'rollup'
import { minify } from 'terser'

// Preserve the public JS calling convention across compilers that emit anonymous
// callbacks, mangle export names, or lower optional parameters to required ones.
const facadeSource = `
import * as port from 'implementation'
export const sources = port.sources
export function componentsToDebugString(components) { return port.componentsToDebugString(components) }
export function getFullscreenElement() { return port.getFullscreenElement() }
export function getUnstableAudioFingerprint() { return port.getUnstableAudioFingerprint() }
export function getUnstableCanvasFingerprint(options) { return port.getUnstableCanvasFingerprint(options) }
export function getUnstableHardwareConcurrency() { return port.getUnstableHardwareConcurrency() }
export function getUnstableScreenFrame() { return port.getUnstableScreenFrame() }
export function getUnstableScreenResolution() { return port.getUnstableScreenResolution() }
export function getWebGLContext(cache) { return port.getWebGLContext(cache) }
export function hashComponents(components) { return port.hashComponents(components) }
export function isAndroid() { return port.isAndroid() }
export function isChromium() { return port.isChromium() }
export function isDesktopWebKit() { return port.isDesktopWebKit() }
export function isEdgeHTML() { return port.isEdgeHTML() }
export function isGecko() { return port.isGecko() }
export function isSamsungInternet() { return port.isSamsungInternet() }
export function isTrident() { return port.isTrident() }
export function isWebKit() { return port.isWebKit() }
export function load(options = undefined) { return port.load(options) }
export function loadSources(sources, options, exclude, chunk) { return port.loadSources(sources, options, exclude, chunk) }
function x64hash128(input, seed) { return port.murmurX64Hash128(input, seed) }
export { x64hash128 as murmurX64Hash128 }
export function prepareForSources(delay = undefined) { return port.prepareForSources(delay) }
export function transformSource(source, transform) { return port.transformSource(source, transform) }
export function withIframe(action, html, poll = undefined) { return port.withIframe(action, html, poll) }
export default { load, hashComponents, componentsToDebugString }
`

export async function packageFingerprint(out, banner, source, {
  production = source, passes = 1, defaultsTo, facade = false,
} = {}) {
  const files = {}
  const formats = { esm: 'fp.esm', iife: 'fp', cjs: 'fp.cjs', umd: 'fp.umd' }
  for (const code of new Set([source, production])) {
    const bundle = await rollup({
      input: facade ? 'facade' : 'implementation',
      treeshake: false,
      plugins: [{
        name: 'fingerprintjs',
        resolveId(id) {
          if (id === 'facade' || id === 'implementation') return id
          throw new Error(`Unexpected dependency ${id}`)
        },
        load(id) { return id === 'facade' ? facadeSource : code },
      }],
    })
    try {
      for (const [format, file] of Object.entries(formats)) {
        const { output } = await bundle.generate({ format, name: 'FingerprintJS', exports: 'named' })
        const body = output[0].code
        if (code === source) files[file + '.js'] = banner + '\n' + body
        if (code === production && format !== 'cjs') {
          const result = await minify(body, {
            compress: { passes }, module: format === 'esm', safari10: true,
            format: { comments: false, preamble: banner },
          })
          if (!result.code) throw new Error(`Empty ${format} output`)
          files[file + '.min.js'] = result.code + '\n'
        }
      }
    } finally {
      await bundle.close()
    }
  }
  for (const dir of defaultsTo ? [out, defaultsTo] : [out]) {
    await Promise.all(Object.entries(files).map(([file, code]) => writeFile(join(dir, file), code)))
  }
  return {
    esm: files['fp.esm.js'], esmMin: files['fp.esm.min.js'], iifeMin: files['fp.min.js'],
    facadeBytes: facade ? Buffer.byteLength(facadeSource) : 0,
  }
}
