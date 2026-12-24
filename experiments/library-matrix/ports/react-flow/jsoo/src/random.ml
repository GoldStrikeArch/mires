(* js_of_ocaml ints are 32-bit and `*` wraps like Math.imul. *)
let mulberry32 seed =
  let state = ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = (s lxor (s lsr 15)) * (1 lor s) in
    let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let mix h v = (h * 31) + v

let hash_string h s =
  let hash = ref h in
  for i = 0 to String.length s - 1 do
    hash := mix !hash (Char.code (String.unsafe_get s i))
  done;
  !hash
