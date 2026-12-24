(* The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32. OCaml's [int]
   has 32 bits under js_of_ocaml, so its arithmetic wraps as JavaScript's does. *)

type t = unit -> float

let lcg () : t =
  let s = ref 1. in
  fun () ->
    s := Float.rem ((1664525. *. !s) +. 1013904223.) 4294967296.;
    !s /. 4294967296.

let jiggle (random : t) = (random () -. 0.5) *. 1e-6

let mulberry32 seed : t =
  let state = ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = (s lxor (s lsr 15)) * (1 lor s) in
    let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.
