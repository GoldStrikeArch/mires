(* The seeded program of libraries/immutable/reference.mjs. [Host] reads the input and builds the
   result. *)

let mix hash value = (hash * 31) + value

let text_hash text =
  let hash = ref 0 in
  for i = 0 to String.length text - 1 do
    hash := mix !hash (Char.code (String.unsafe_get text i))
  done;
  !hash

let mulberry32 seed =
  let state = ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let t = (!state lxor (!state lsr 15)) * (1 lor !state) in
    let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
    let t = t lxor (t lsr 14) in
    (* [t >>> 0] as a float *)
    let unsigned = if t < 0 then float_of_int t +. 4294967296. else float_of_int t in
    unsigned /. 4294967296.

module Map_phase (Key : Keys.S) = struct
  module Map = Immutable_map.Make (Key)

  let run input key key_hash next int out =
    let map_ops = Host.map_ops input and keep = Host.keep input in
    let detail = Host.detail input and keys = Host.keys input in
    let random_key () = key (int keys) in
    let map = ref Map.empty in
    let versions = ref [] in
    let found = ref 0 in
    for i = 0 to map_ops - 1 do
      let r = next () in
      if r < 0.6 then map := Map.set !map (random_key ()) i
      else if r < 0.8 then map := Map.remove !map (random_key ())
      else if r < 0.95 then found := mix !found (Map.get !map (random_key ()) (-1))
      else if r < 0.99 then map := Map.update !map (random_key ()) 0 (fun value -> value + 1)
      else
        map :=
          Map.with_mutations !map (fun draft ->
              for j = 0 to 31 do
                if j mod 4 = 3 then ignore (Map.remove draft (random_key ()))
                else ignore (Map.set draft (random_key ()) (i + j))
              done);
      if keep > 0 && i mod keep = 0 then versions := !map :: !versions;
      if detail then out := [| !map.size; !found |] :: !out
    done;
    versions := !map :: !versions;
    List.iter
      (fun (version : Map.t) ->
        let hits = ref 0 in
        for _ = 0 to 15 do
          if Map.has version (random_key ()) then incr hits
        done;
        out := [| version.size; !hits |] :: !out)
      (List.rev !versions);
    let order = ref 0 in
    Map.iter !map (fun key value -> order := mix (mix !order (key_hash key)) value);
    out := [| !map.size; !found; !order |] :: !out
end

module Text_phase = Map_phase (Keys.Text)
module Number_phase = Map_phase (Keys.Number)

let run_list input next int out =
  let open Immutable_list in
  let list_ops = Host.list_ops input and keep = Host.keep input in
  let detail = Host.detail input and salt = Host.salt input in
  let list = ref (empty ()) in
  let versions = ref [] in
  let found = ref 0 in
  let random_value list = if list.size > 0 then get list (int list.size) (-1) else -1 in
  for i = 0 to list_ops - 1 do
    let r = next () in
    if r < 0.5 then list := push !list (i + salt)
    else if r < 0.75 then begin
      if !list.size > 0 then list := set !list (int !list.size) (i - salt)
    end
    else if r < 0.9 then found := mix !found (random_value !list)
    else if r < 0.94 then list := pop !list
    else if r < 0.97 then list := unshift !list (-i - salt)
    else if r < 0.99 then list := shift !list
    else if r < 0.995 then begin
      let start = int 3 in
      let stop = !list.size - int 3 in
      list := slice !list start stop
    end
    else
      list :=
        with_mutations !list (fun draft ->
            for j = 0 to 31 do
              ignore (push draft (i + j))
            done);
    if keep > 0 && i mod keep = 0 then versions := !list :: !versions;
    if detail then out := [| !list.size; !found |] :: !out
  done;
  versions := !list :: !versions;
  List.iter
    (fun version ->
      let sample = ref 0 in
      for _ = 0 to 15 do
        sample := mix !sample (random_value version)
      done;
      out := [| version.size; !sample |] :: !out)
    (List.rev !versions);
  let order = ref 0 in
  iter !list (fun value -> order := mix !order value);
  out := [| !list.size; !found; !order |] :: !out

let run input =
  let next = mulberry32 (Host.seed input) in
  let int n = int_of_float (next () *. float_of_int n) in
  let out = ref [] in
  let salt = Host.salt input in
  (match Host.key_style input with
  | "int" ->
      let stride = Host.stride input in
      Number_phase.run input (fun n -> (n * stride) + salt) Fun.id next int out
  | "collide" ->
      (* Every key has the same length and the same hash: "Aa" and "BB" hash alike. *)
      let key n =
        let text = ref ("s" ^ string_of_int salt ^ "-") in
        for bit = 0 to 7 do
          text := !text ^ if (n asr bit) land 1 = 1 then "BB" else "Aa"
        done;
        !text
      in
      Text_phase.run input key text_hash next int out
  | _ ->
      Text_phase.run input
        (fun n -> "k" ^ Int64.to_string (Int64.add (Int64.of_int n) (Int64.of_int salt)))
        text_hash next int out);
  run_list input next int out;
  Host.result (List.rev !out)
