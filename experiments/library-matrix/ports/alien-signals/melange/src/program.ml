(* The seeded program of `libraries/alien-signals/reference.mjs`. *)

type input = {
  seed : int;
  salt : int;
  width : int;
  layers : int;
  scopes : int;
  effects : int;
  steps : int;
  writes : int;
  churn : int;
  detail : bool;
}

let mulberry32 seed =
  let state = ref seed in
  fun [@u] () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = Js.Math.imul (s lxor (s lsr 15)) (1 lor s) in
    let t = (t + Js.Math.imul (t lxor (t lsr 7)) (61 lor t)) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let mix hash value = Js.Math.imul hash 31 + value

let run input =
  System.reset ();
  let next = mulberry32 input.seed in
  let int n = int_of_float ((next () [@u]) *. float_of_int n) in
  let value () = int 1000 + (16 * input.salt) in
  let width = input.width in
  let computes = ref 0 and runs = ref 0 and cleanups = ref 0 and sink = ref 0 in

  let sources = Array.init width (fun _ -> Signals.signal (value ())) in
  let write () =
    let source = sources.(int width) in
    source.write (value ()) [@u]
  in
  let layer = ref (Array.map (fun (s : Signals.signal) -> s.read) sources) in
  for _ = 1 to input.layers do
    let below = !layer in
    layer :=
      Array.init width (fun i ->
          let a = below.(i) in
          let b = below.(int width) in
          let c = below.(int width) in
          let kind = int 4 in
          Signals.computed (fun [@u] () ->
              incr computes;
              let x = (a () [@u]) in
              match kind with
              | 0 -> if x land 1 = 1 then x + (b () [@u]) else x - (c () [@u])
              | 1 ->
                let y = x + (b () [@u]) in
                y + (c () [@u])
              | 2 -> x land 15
              | _ -> x + 1))
  done;
  let top = !layer in

  let watch nested =
    let a = top.(int width) in
    let b = top.(int width) in
    let c = sources.(int width).read in
    let (_dispose : unit -> unit[@u]) =
      Signals.effect_ (fun [@u] () ->
          incr runs;
          let x = (a () [@u]) in
          sink := mix !sink (x + (b () [@u]));
          if nested then begin
            let (_dispose : unit -> unit[@u]) =
              Signals.effect_ (fun [@u] () ->
                  incr runs;
                  sink := mix !sink (c () [@u]);
                  None)
            in
            ()
          end;
          Some (fun [@u] () -> incr cleanups))
    in
    ()
  in
  let group () =
    Signals.effect_scope (fun [@u] () ->
        for i = 0 to input.effects - 1 do
          watch (i mod 4 = 3)
        done)
  in

  let scopes = Array.init input.scopes (fun _ -> group ()) in
  let out = ref [] in
  for step = 0 to input.steps - 1 do
    Signals.start_batch ();
    for _ = 1 to input.writes do
      write ()
    done;
    Signals.end_batch ();
    write ();
    let live = Array.length scopes in
    if input.churn > 0 && live > 0 && step mod input.churn = input.churn - 1 then begin
      let index = int live in
      (scopes.(index) () [@u]);
      scopes.(index) <- group ()
    end;
    if input.detail then out := [| !sink; !computes; !runs; !cleanups |] :: !out
  done;
  let values = Array.fold_left (fun hash read -> mix hash (read () [@u])) 0 top in
  Array.iter (fun dispose -> (dispose () [@u])) scopes;
  (sources.(0).write (value ()) [@u]);
  Array.of_list (List.rev ([| !sink; !computes; !runs; !cleanups; values |] :: !out))
