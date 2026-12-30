// The mulberry32 generator.
type t = {mutable state: int}

@val external imul: (int, int) => int = "Math.imul"

let make = state => {state: state}

let next = random => {
  random.state = random.state + 0x6d2b79f5
  let {state} = random
  let t = imul(state ^^^ state >>> 15, 1 ||| state)
  let t = t + imul(t ^^^ t >>> 7, 61 ||| t) ^^^ t
  let bits = Int.toFloat(t ^^^ t >>> 14)
  (bits < 0.0 ? bits + 4294967296.0 : bits) / 4294967296.0
}

let below = (random, limit) => (random->next * Int.toFloat(limit))->Float.toInt

let pick = (random, items) => items->Array.getUnsafe(random->below(items->Array.length))
