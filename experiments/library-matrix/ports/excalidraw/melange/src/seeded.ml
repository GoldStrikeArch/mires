(* The random generator of roughjs, which the package also takes its nonces from. A seed is never 0,
   where roughjs would fall back to Math.random. [int] is 32 bits wide and [*] wraps around. *)

type t = { mutable seed : int }

let create seed = { seed }

let next random =
  random.seed <- 48271 * random.seed;
  float_of_int (random.seed land 0x7fffffff) /. 2147483648.

let shared = create 1
let reseed seed = shared.seed <- seed

(* [randomInteger] of @excalidraw/common: a new seed or version nonce. *)
let integer () = int_of_float (next shared *. 2147483648.)
