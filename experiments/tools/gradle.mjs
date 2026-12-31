import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const GRADLE_VERSION = '9.4.1'
export const KOTLIN_PLUGIN = '2.4.10'

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..')

export function defaultGradleBin(root = repoRoot) {
  return resolve(root, `experiments/fingerprintjs-kotlin/build/toolchains/gradle-${GRADLE_VERSION}/bin/gradle`)
}

export function resolveGradleBin({ root = repoRoot, env = process.env } = {}) {
  const gradle = env.GRADLE_BIN || defaultGradleBin(root)
  if (!existsSync(gradle)) {
    throw new Error(
      `Gradle ${GRADLE_VERSION} not found at ${gradle}; run experiments/fingerprintjs-kotlin/tools/build.mjs once (it downloads and verifies it) or set GRADLE_BIN`,
    )
  }
  return gradle
}
