(* The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
   `react-hooks` entry (libraries/js-framework/reference.mjs). *)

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

let next = ref (mulberry32 0)
let next_id = ref 1
let rows = ref 1000

let reset ~seed ~first_id ~count =
  next := mulberry32 seed;
  next_id := first_id;
  rows := count

let random max = int_of_float (Float.round (!next () *. 1000.)) mod max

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

let pick words = words.(random (Array.length words))

let build_data count =
  Array.init count (fun _ ->
      let id = !next_id in
      next_id := id + 1;
      let adjective = pick adjectives in
      let colour = pick colours in
      let noun = pick nouns in
      { id; label = adjective ^ " " ^ colour ^ " " ^ noun })

let initial_state = { data = [||]; selected = 0 }

let rec find_index data id i = if data.(i).id = id then i else find_index data id (i + 1)

let reducer { data; selected } action =
  match action with
  | Run -> { data = build_data !rows; selected = 0 }
  | Run_lots -> { data = build_data (!rows * 10); selected = 0 }
  | Add -> { data = Array.append data (build_data !rows); selected }
  | Update ->
    let new_data = Array.copy data in
    let i = ref 0 in
    while !i < Array.length new_data do
      let r = new_data.(!i) in
      new_data.(!i) <- { id = r.id; label = r.label ^ " !!!" };
      i := !i + 10
    done;
    { data = new_data; selected }
  | Clear -> { data = [||]; selected = 0 }
  | Swap_rows ->
    let new_data = Array.copy data in
    let last = !rows - 2 in
    if Array.length data > last then begin
      let d1 = new_data.(1) in
      let d998 = new_data.(last) in
      new_data.(1) <- d998;
      new_data.(last) <- d1
    end;
    { data = new_data; selected }
  | Remove id ->
    let index = find_index data id 0 in
    let before = Array.sub data 0 index in
    { data = Array.append before (Array.sub data (index + 1) (Array.length data - index - 1)); selected }
  | Select id -> { data; selected = id }
