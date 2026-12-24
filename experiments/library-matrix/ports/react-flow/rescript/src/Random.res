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

let mix = (h, v) => (Math.Int.imul(h, 31) + v) ||| 0

let hashString = (h, s) => {
  let hash = ref(h)
  for i in 0 to String.length(s) - 1 {
    hash := mix(hash.contents, String.charCodeAtUnsafe(s, i))
  }
  hash.contents
}
