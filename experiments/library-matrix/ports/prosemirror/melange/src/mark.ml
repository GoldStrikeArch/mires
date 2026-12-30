open Model

let equal a b = a == b || (a.mark_type == b.mark_type && Json.equal_fields a.mark_attrs b.mark_attrs)
let same_set a b = a == b || (Array.length a = Array.length b && Array.for_all2 equal a b)
let is_in_set mark set = Array.exists (equal mark) set
let type_is_in_set ty set = Array.exists (fun mark -> mark.mark_type == ty) set
let excludes ty other = Array.memq other ty.excluded

(* The set with [mark] added, in the order of the schema and without the marks it excludes. *)
let add_to_set mark set =
  let result = Dynarray.create () in
  let rec add i placed =
    if i = Array.length set then begin
      if not placed then Dynarray.add_last result mark;
      Dynarray.to_array result
    end
    else
      let other = set.(i) in
      if equal mark other then set
      else if excludes mark.mark_type other.mark_type then add (i + 1) placed
      else if excludes other.mark_type mark.mark_type then set
      else begin
        let goes_here = (not placed) && other.mark_type.rank > mark.mark_type.rank in
        if goes_here then Dynarray.add_last result mark;
        Dynarray.add_last result other;
        add (i + 1) (placed || goes_here)
      end
  in
  add 0 false

let remove_from_set mark set =
  match Array.find_index (equal mark) set with
  | Some i -> Array.append (Array.sub set 0 i) (Array.sub set (i + 1) (Array.length set - i - 1))
  | None -> set

let set_of marks =
  if Array.length marks = 0 then no_marks
  else begin
    let set = Array.copy marks in
    Array.stable_sort (fun a b -> Int.compare a.mark_type.rank b.mark_type.rank) set;
    set
  end

let create ?attrs ty =
  match (attrs, Lazy.force ty.instance) with
  | None, Some instance -> instance
  | _ -> { mark_type = ty; mark_attrs = Attributes.compute ~owner:ty.mark_name ty.mark_attributes attrs }

let to_json { mark_type; mark_attrs } =
  let attrs = if Name_map.is_empty mark_attrs then [] else [ ("attrs", Json.Object mark_attrs) ] in
  Json.obj (("type", Json.string mark_type.mark_name) :: attrs)

let attrs_of_json = function Some (Json.Object attrs) -> Some attrs | _ -> None

let of_json schema = function
  | Some (Json.Object fields) -> (
      let name = Option.value (Json.find_string "type" fields) ~default:"undefined" in
      match Name_map.find name schema.mark_types with
      | Some ty -> create ty ?attrs:(attrs_of_json (Name_map.find "attrs" fields))
      | None -> Error.range "There is no mark type %s in this schema" name)
  | _ -> Error.range "Invalid input for Mark.fromJSON"
