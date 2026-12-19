export const kernelInputs = {
  ascii: 'abcdefghijklmnopqrstuvwxyz0123456789'.repeat(64),
  unicode: '😀Zażółć中𝌆—browser-fingerprint—'.repeat(48),
}

export function kernelSource(url) {
  return `import { murmurX64Hash128 as hash } from ${JSON.stringify(url)}
    export function run(input) { return hash(input.text, input.seed) }`
}
