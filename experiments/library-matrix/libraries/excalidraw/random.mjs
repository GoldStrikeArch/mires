export const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}

const mix = (hash, value) => (Math.imul(hash, 31) + value) | 0

const hashString = (hash, text) => {
  for (let i = 0; i < text.length; i++) hash = mix(hash, text.charCodeAt(i))
  return hash
}

// Coordinates to 1/256 of a pixel; `detail` and the bounds compare them exactly.
const hashNumber = (hash, value) => mix(hash, Math.floor(value * 256) | 0)

const hashPlacement = (hash, element) => {
  hash = hashString(hash, element.id)
  hash = hashNumber(hash, element.x)
  hash = hashNumber(hash, element.y)
  hash = hashNumber(hash, element.width)
  hash = hashNumber(hash, element.height)
  return mix(hashNumber(hash, element.angle), element.version)
}

export const hashPlacements = (elements) => elements.reduce(hashPlacement, 17)

export const hashScene = (elements) => {
  let hash = 17
  for (const element of elements) {
    hash = hashPlacement(hash, element)
    hash = hashString(hash, element.index)
    hash = mix(hash, element.versionNonce)
    hash = mix(hash, element.isDeleted ? 1 : 0)
    hash = mix(hash, element.strokeWidth)
    hash = mix(hash, element.roundness ? element.roundness.type : 0)
    hash = hashString(hash, element.backgroundColor)
    for (const id of element.groupIds) hash = hashString(hash, id)
    for (const [x, y] of element.points ?? []) hash = hashNumber(hashNumber(hash, x), y)
  }
  return hash
}
