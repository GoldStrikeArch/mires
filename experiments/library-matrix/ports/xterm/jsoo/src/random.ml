(* The mulberry32 generator. Integers are 32 bits wide and wrap around. *)

type t = { mutable state : int }

let create state = { state }

let next random =
  random.state <- random.state + 0x6d2b79f5;
  let state = random.state in
  let t = (state lxor (state lsr 15)) * (1 lor state) in
  let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
  let bits = float_of_int (t lxor (t lsr 14)) in
  (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let below random limit = int_of_float (next random *. float_of_int limit)
let pick random items = items.(below random (Array.length items))
