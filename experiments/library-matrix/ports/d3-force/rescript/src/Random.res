// The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32.

type t = unit => float

let lcg = (): t => {
  let s = ref(1.)
  () => {
    s := mod_float(1664525. *. s.contents +. 1013904223., 4294967296.)
    s.contents /. 4294967296.
  }
}

let jiggle = (random: t) => (random() -. 0.5) *. 1e-6

external imul: (int, int) => int = "Math.imul"

let mulberry32 = (seed): t => {
  let state = ref(seed)
  () => {
    state := state.contents + 0x6d2b79f5
    let s = state.contents
    let t = imul(lxor(s, lsr(s, 15)), lor(1, s))
    let t = lxor(t + imul(lxor(t, lsr(t, 7)), lor(61, t)), t)
    let bits = lxor(t, lsr(t, 14))->Int.toFloat
    (bits < 0. ? bits +. 4294967296. : bits) /. 4294967296.
  }
}
