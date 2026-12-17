import LZString from '../node_modules/lz-string/matrix-entry.mjs'

export function run(input) {
  return LZString.compressToBase64(input)
}
