(* The generator and the hash of program.mjs. *)
let mulberry32 seed =
  let state = ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = Js.Math.imul (s lxor (s lsr 15)) (1 lor s) in
    let t = (t + Js.Math.imul (t lxor (t lsr 7)) (61 lor t)) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let mix hash value = Js.Math.imul hash 31 + value

let hash_string hash text =
  let hash = ref hash in
  for i = 0 to String.length text - 1 do
    hash := mix !hash (Char.code (String.unsafe_get text i))
  done;
  !hash
