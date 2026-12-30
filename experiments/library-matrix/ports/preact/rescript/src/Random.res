let mulberry32 = seed => {
  let state = ref(seed)
  () => {
    state := (state.contents + 0x6d2b79f5) ||| 0
    let s = state.contents
    let t = Math.Int.imul(s ^^^ (s >>> 15), 1 ||| s)
    let t = (t + Math.Int.imul(t ^^^ (t >>> 7), 61 ||| t)) ^^^ t
    let bits = Int.toFloat(t ^^^ (t >>> 14))
    (bits < 0. ? bits +. 4294967296. : bits) /. 4294967296.
  }
}

let hashString = (hash, text) => {
  let hash = ref(hash)
  for i in 0 to text->String.length - 1 {
    hash := (Math.Int.imul(hash.contents, 31) + text->String.charCodeAtUnsafe(i)) ||| 0
  }
  hash.contents
}
