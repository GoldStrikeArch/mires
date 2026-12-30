(* A pipeline of step maps. A mirror records that one map undoes another: a position deleted by the first is then
   recovered at the second. *)

type t = {
  mutable maps : Step_map.t Dynarray.t;
  mutable mirrors : (int * int) Dynarray.t option;
  from : int;
  mutable upto : int;
  mutable owns_data : bool;  (** False while the arrays are shared with the mapping that this is a slice of. *)
}

let create () = { maps = Dynarray.create (); mirrors = None; from = 0; upto = 0; owns_data = true }
let slice mapping from = { mapping with from; upto = Dynarray.length mapping.maps; owns_data = false }

let mirror_of mapping n =
  let rec find mirrors i =
    if i = Dynarray.length mirrors then None
    else
      let a, b = Dynarray.get mirrors i in
      if a = n then Some b else if b = n then Some a else find mirrors (i + 1)
  in
  Option.bind mapping.mirrors (fun mirrors -> find mirrors 0)

let set_mirror mapping a b =
  match mapping.mirrors with
  | Some mirrors -> Dynarray.add_last mirrors (a, b)
  | None -> mapping.mirrors <- Some (Dynarray.of_array [| (a, b) |])

let append_map ?mirror mapping map =
  if not mapping.owns_data then begin
    mapping.maps <- Dynarray.copy mapping.maps;
    mapping.mirrors <- Option.map Dynarray.copy mapping.mirrors;
    mapping.owns_data <- true
  end;
  Dynarray.add_last mapping.maps map;
  mapping.upto <- Dynarray.length mapping.maps;
  Option.iter (set_mirror mapping (mapping.upto - 1)) mirror

let append_inverted target mapping =
  let total = Dynarray.length target.maps + mapping.upto - mapping.from in
  for i = mapping.upto - 1 downto mapping.from do
    let mirror =
      match mirror_of mapping i with
      | Some mirror when mirror > i && mirror < mapping.upto -> Some (total - (mirror - mapping.from) - 1)
      | _ -> None
    in
    append_map target (Step_map.invert (Dynarray.get mapping.maps i)) ?mirror
  done

let invert mapping =
  let inverse = create () in
  append_inverted inverse mapping;
  inverse

let map_result ?assoc mapping pos : Step_map.result =
  let rec go i pos deletion =
    if i >= mapping.upto then { Step_map.pos; deletion; recover = None }
    else
      let result = Step_map.map_result (Dynarray.get mapping.maps i) pos ?assoc in
      let recovered =
        Option.bind result.recover (fun recovery ->
            match mirror_of mapping i with
            | Some mirror when mirror > i && mirror < mapping.upto -> Some (mirror, recovery)
            | _ -> None)
      in
      match recovered with
      | Some (mirror, recovery) ->
          go (mirror + 1) (Step_map.recover (Dynarray.get mapping.maps mirror) recovery) deletion
      | None -> go (i + 1) result.pos (Step_map.merge_deletions deletion result.deletion)
  in
  go mapping.from pos Step_map.nothing_deleted

let map ?assoc mapping pos =
  let rec go i pos =
    if i >= mapping.upto then pos else go (i + 1) (Step_map.map (Dynarray.get mapping.maps i) pos ?assoc)
  in
  if Option.is_some mapping.mirrors then (map_result mapping pos ?assoc).pos else go mapping.from pos
