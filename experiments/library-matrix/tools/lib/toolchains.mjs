import { isDeepStrictEqual } from 'node:util'

export function verifyToolchains(states) {
  const seen = new Map()
  for (const { fresh, receipt } of states) {
    if (!fresh) continue
    const { language, library, meta } = receipt
    if (!language || !meta?.toolchain || !Object.keys(meta.toolchain).length) {
      throw Error(`Missing toolchain for ${library}/${language}`)
    }
    const prior = seen.get(language)
    if (prior && !isDeepStrictEqual(prior.meta.toolchain, meta.toolchain)) {
      throw Error(`Mixed ${language} toolchains for ${prior.library} and ${library}. Rebuild the selected ports together.`)
    }
    seen.set(language, receipt)
  }
}
