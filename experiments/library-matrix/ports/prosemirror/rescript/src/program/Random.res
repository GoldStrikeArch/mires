// mulberry32: a seeded generator of [0, 1).

type t = {mutable state: int}

let make = seed => {state: seed}

let next = random => {
  random.state = random.state + 0x6d2b79f5
  let s = random.state
  let t = Math.Int.imul(s ^^^ s >>> 15, 1 ||| s)
  let t = t + Math.Int.imul(t ^^^ t >>> 7, 61 ||| t) ^^^ t
  let bits = Int.toFloat(t ^^^ t >>> 14)
  (bits < 0. ? bits +. 4294967296. : bits) /. 4294967296.
}

let below = (random, n) => Float.toInt(next(random) *. Int.toFloat(n))
