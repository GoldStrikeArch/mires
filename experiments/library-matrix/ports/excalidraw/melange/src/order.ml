(* element/fractionalIndex.ts: keeps the index of every element in line with the array order. *)

(* Elements without a valid index, and the positions of the elements that bound them. *)
type gap = { lower : int; positions : int array; upper : int }

let index_at (elements : Element.t array) position =
  if position >= 0 && position < Array.length elements then elements.(position).index else None

let is_less a b = String.compare a b < 0

let is_valid index predecessor successor =
  match (index, predecessor, successor) with
  | None, _, _ -> false
  | Some index, Some predecessor, Some successor -> is_less predecessor index && is_less index successor
  | Some index, None, Some successor -> is_less index successor
  | Some index, Some predecessor, None -> is_less predecessor index
  | Some _, None, None -> true

(* Is [candidate] a tighter lower bound, or a later upper bound? *)
let is_beyond candidate bound =
  match (candidate, bound) with
  | Some _, None -> true
  | Some candidate, Some bound -> is_less bound candidate
  | None, _ -> false

let gap lower start stop upper = { lower; positions = Array.init (stop - start) (( + ) start); upper }

let moved_gaps (elements : Element.t array) moved =
  let count = Array.length elements in
  let is_moved position = position < count && Ordered_map.mem moved elements.(position).id in
  let rec skip position = if is_moved position then skip (position + 1) else position in
  let gaps = Dynarray.create () in
  let rec go position =
    if position < count then
      if is_moved position then begin
        let stop = skip position in
        Dynarray.add_last gaps (gap (position - 1) position stop stop);
        go stop
      end
      else go (position + 1)
  in
  go 0;
  Dynarray.to_array gaps

(* The bounds are searched from the last ones that were found. *)
let lower_bound elements last position =
  let bound = index_at elements last and candidate = index_at elements (position - 1) in
  if is_beyond candidate bound then (candidate, position - 1) else (bound, last)

let upper_bound elements last position =
  let bound = index_at elements last in
  let rec search next =
    if next >= Array.length elements then (None, next)
    else
      let candidate = index_at elements next in
      if is_beyond candidate bound then (candidate, next) else search (next + 1)
  in
  if Option.is_some bound && position < last then (bound, last) else search (last + 1)

let invalid_gaps elements =
  let count = Array.length elements in
  let gaps = Dynarray.create () in
  let fits position (predecessor, _) (successor, _) =
    is_valid (index_at elements position) predecessor successor
  in
  let rec extend position lower upper =
    if position = count then (position, lower, upper)
    else
      let next_lower = lower_bound elements lower position in
      let next_upper = upper_bound elements upper position in
      if fits position next_lower next_upper then (position, lower, upper)
      else extend (position + 1) (snd next_lower) (snd next_upper)
  in
  let rec go position lower upper =
    if position < count then begin
      let (_, first) as next_lower = lower_bound elements lower position in
      let (_, last) as next_upper = upper_bound elements upper position in
      if fits position next_lower next_upper then go (position + 1) first last
      else begin
        let stop, lower, upper = extend (position + 1) first last in
        Dynarray.add_last gaps (gap first position stop upper);
        go stop lower upper
      end
    end
  in
  go 0 (-1) 0;
  Dynarray.to_array gaps

(* New indices for the elements in the gaps, by id and in the order of the gaps. *)
let generate elements gaps =
  let indices = Ordered_map.create () in
  let fill { lower; positions; upper } =
    let keys =
      Order_key.many_between (index_at elements lower) (index_at elements upper) (Array.length positions)
    in
    Array.iter2
      (fun position key ->
        let element = elements.(position) in
        Ordered_map.set indices element.Element.id (element, key))
      positions keys
  in
  Array.iter fill gaps;
  indices

let assign indices =
  Ordered_map.iter_values
    (fun (element, index) -> Update.mutate element { Update.none with index = Some index })
    indices

(* Gives a new index to every element whose index does not fit its position. *)
let sync_invalid elements = assign (generate elements (invalid_gaps elements))

let are_valid elements =
  Arrays.for_alli
    (fun position (element : Element.t) ->
      is_valid element.index (index_at elements (position - 1)) (index_at elements (position + 1)))
    elements

let generate_moved elements moved =
  match generate elements (moved_gaps elements moved) with
  | exception Order_key.Invalid_key _ -> None
  | indices ->
      let candidate (element : Element.t) =
        match Ordered_map.find_opt indices element.id with
        | Some (_, index) -> { element with index = Some index }
        | None -> element
      in
      if are_valid (Array.map candidate elements) then Some indices else None

(* Gives new indices to the moved elements only; to every wrong one if that is not enough. *)
let sync_moved elements moved =
  match generate_moved elements moved with
  | Some indices -> assign indices
  | None -> sync_invalid elements

let compare (a : Element.t) (b : Element.t) =
  match (a.index, b.index) with
  | Some x, Some y when not (String.equal x y) -> String.compare x y
  | _ -> if String.compare a.id b.id < 0 then -1 else 1
