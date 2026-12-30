// The generator and the hash of program.mjs.
let mulberry32 = (seed: int) => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = Math.Int.imul(s ^^^ s >>> 15, 1 ||| s)
    let t = (t + Math.Int.imul(t ^^^ t >>> 7, 61 ||| t)) ^^^ t
    let bits = Int.toFloat(t ^^^ t >>> 14)
    (bits < 0. ? bits + 4294967296. : bits) / 4294967296.
  }
}

let mix = (hash, value) => Math.Int.imul(hash, 31) + value

let hashString = (hash, text) => {
  let hash = ref(hash)
  for i in 0 to String.length(text) - 1 {
    hash := mix(hash.contents, String.charCodeAtUnsafe(text, i))
  }
  hash.contents
}
