(* Int32 for the wrap-around arithmetic of the original. *)
let mulberry32 seed =
  let state = ref (Int32.of_int seed) in
  fun () ->
    let open Int32 in
    let ( ^ ) = logxor and ( >>> ) = shift_right_logical in
    state := add !state 0x6d2b79f5l;
    let s = !state in
    let t = mul (s ^ (s >>> 15)) (logor 1l s) in
    let t = add t (mul (t ^ (t >>> 7)) (logor 61l t)) ^ t in
    let bits = to_float (t ^ (t >>> 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let below next max = int_of_float (next () *. float_of_int max)

let hash_text hash text =
  Host.fold_code_units (fun value unit -> Int32.(add (mul value 31l) (of_int unit))) hash text
