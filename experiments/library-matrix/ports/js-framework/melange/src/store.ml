(* The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
   `react-hooks` entry (libraries/js-framework/reference.mjs). *)
let mulberry32 seed =
  let state = ref seed in
  fun [@u] () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = Js.Math.imul (s lxor (s lsr 15)) (1 lor s) in
    let t = (t + Js.Math.imul (t lxor (t lsr 7)) (61 lor t)) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let next = ref (mulberry32 0)
let next_id = ref 1
let rows = ref 1000

let reset ~seed ~first_id ~count =
  next := mulberry32 seed;
  next_id := first_id;
  rows := count

let random max = int_of_float (Js.Math.round ((!next () [@u]) *. 1000.)) mod max

let adjectives =
  [| "pretty"; "large"; "big"; "small"; "tall"; "short"; "long"; "handsome"; "plain"; "quaint"; "clean"; "elegant";
     "easy"; "angry"; "crazy"; "helpful"; "mushy"; "odd"; "unsightly"; "adorable"; "important"; "inexpensive"; "cheap";
     "expensive"; "fancy" |]

let colours = [| "red"; "yellow"; "blue"; "green"; "pink"; "brown"; "purple"; "brown"; "white"; "black"; "orange" |]

let nouns =
  [| "table"; "chair"; "house"; "bbq"; "desk"; "car"; "pony"; "cookie"; "sandwich"; "burger"; "pizza"; "mouse";
     "keyboard" |]

type row = { id : int; label : string }
type state = { data : row array; selected : int }
type action = Run | Run_lots | Add | Update | Clear | Swap_rows | Remove of int | Select of int

let pick words = Array.unsafe_get words (random (Array.length words))

let build_data count =
  Array.init count (fun _ ->
      let id = !next_id in
      next_id := id + 1;
      let adjective = pick adjectives in
      let colour = pick colours in
      let noun = pick nouns in
      { id; label = adjective ^ " " ^ colour ^ " " ^ noun })

let initial_state = { data = [||]; selected = 0 }

let reducer { data; selected } action =
  match action with
  | Run -> { data = build_data !rows; selected = 0 }
  | Run_lots -> { data = build_data (!rows * 10); selected = 0 }
  | Add -> { data = Js.Array.concat ~other:(build_data !rows) data; selected }
  | Update ->
    let new_data = Js.Array.copy data in
    let i = ref 0 in
    while !i < Array.length new_data do
      let r = Array.unsafe_get new_data !i in
      Array.unsafe_set new_data !i { id = r.id; label = r.label ^ " !!!" };
      i := !i + 10
    done;
    { data = new_data; selected }
  | Clear -> { data = [||]; selected = 0 }
  | Swap_rows ->
    let new_data = Js.Array.copy data in
    let last = !rows - 2 in
    if Array.length data > last then begin
      let d1 = Array.unsafe_get new_data 1 in
      let d998 = Array.unsafe_get new_data last in
      Array.unsafe_set new_data 1 d998;
      Array.unsafe_set new_data last d1
    end;
    { data = new_data; selected }
  | Remove id ->
    let index = Js.Array.findIndex ~f:(fun (d : row) -> d.id = id) data in
    let before = Js.Array.slice ~start:0 ~end_:index data in
    { data = Js.Array.concat ~other:(Js.Array.slice ~start:(index + 1) data) before; selected }
  | Select id -> { data; selected = id }
