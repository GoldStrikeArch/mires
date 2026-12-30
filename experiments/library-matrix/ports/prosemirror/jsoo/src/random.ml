(* mulberry32: a seeded generator of [0, 1). [int] is 32 bits wide and [*] wraps around. *)

type t = { mutable state : int }

let create seed = { state = seed }

let next random =
  random.state <- random.state + 0x6d2b79f5;
  let s = random.state in
  let t = (s lxor (s lsr 15)) * (1 lor s) in
  let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
  let r = t lxor (t lsr 14) in
  (* the unsigned reading of r *)
  (if r < 0 then float_of_int r +. 4294967296. else float_of_int r) /. 4294967296.

let below random n = int_of_float (next random *. float_of_int n)
