// The random generator of roughjs, which the package also takes its nonces from. A seed is never 0,
// where roughjs would fall back to Math.random.

type t = {mutable seed: int}

let make = seed => {seed: seed}

let next = random => {
  random.seed = Math.Int.imul(48271, random.seed)
  Int.toFloat(0x7fffffff &&& random.seed) /. 2147483648.
}

let shared = make(1)
let reseed = seed => shared.seed = seed

/** `randomInteger` of @excalidraw/common: a new seed or version nonce. */
let integer = () => Float.toInt(next(shared) *. 2147483648.)
