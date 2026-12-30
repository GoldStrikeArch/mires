// Input k of the unbounded sequence of distinct bench inputs: every word of twelve or more letters
// in the source text has its letters rotated by a per-position amount drawn from k. The rotation is
// a bijection that keeps case, digits and length, so names stay distinct, no keyword (at most ten
// letters) can appear, and the token stream and tree shape are those of the original.

const LONG_WORD = /(?<![\\\w$])[A-Za-z_$][\w$]{11,}/g

function mulberry32(seed) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let mixed = Math.imul(state ^ (state >>> 15), state | 1)
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61)
    return (mixed ^ (mixed >>> 14)) >>> 0
  }
}

export function variant(input, k) {
  const random = mulberry32(k)
  const shifts = Array.from({ length: 12 }, () => random() % 26)
  const rotate = (word) => {
    let rotated = ''
    for (let index = 0; index < word.length; index++) {
      const code = word.charCodeAt(index)
      const base = code >= 97 && code <= 122 ? 97 : code >= 65 && code <= 90 ? 65 : 0
      rotated += base ? String.fromCharCode(base + ((code - base + shifts[index % 12]) % 26)) : word[index]
    }
    return rotated
  }
  const sources = input.sources.map((source) => source.replace(LONG_WORD, rotate))
  // Some corpus cases, but no benched one, have no such word. They get one more source.
  if (sources.every((source, index) => source === input.sources[index])) sources.push(`// ${k}`)
  return { ...input, sources }
}
