// Hash.js of Immutable.js 5.2.1 for the two key kinds of the contract.

/** `smi`: folds the sign bit into bit 30, so every hash is a 31-bit small integer. */
let smi = i32 => i32 >>> 1 &&& 0x40000000 ||| (i32 &&& 0xbfffffff)

/** What the map needs of a key: `hash`, `hashCollisionKey` and `is`. */
module type Key = {
  type t
  let hash: t => int
  /** The secondary hash that indexes a large collision node. */
  let hashCollision: t => int
  let equal: (t, t) => bool
}

let polynomial = (base, text) => {
  let hashed = ref(0)
  for i in 0 to String.length(text) - 1 {
    hashed := base * hashed.contents + text->String.charCodeAtUnsafe(i)
  }
  hashed.contents
}

module Text: Key with type t = string = {
  type t = string
  /** `hashString`, the JVM's string hash. */
  let hash = text => smi(polynomial(31, text))
  /** Immutable draws an odd base at random per process. This is the fallback of its formula. */
  let hashCollision = text => polynomial(0x9e37, text)
  let equal = (a: string, b: string) => a === b
}

module Number: Key with type t = int = {
  type t = int
  /** `hashNumber` of an int32. */
  let hash = smi
  let hashCollision = smi
  let equal = (a: int, b: int) => a === b
}
