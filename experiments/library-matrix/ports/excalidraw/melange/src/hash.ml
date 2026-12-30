(* A running hash of the scene. *)

let mix hash value = (hash * 31) + value
let text hash text = Platform.fold_utf16 mix hash text
let number hash value = mix hash (int_of_float (Float.floor (value *. 256.)))

let placement hash (element : Element.t) =
  let hash = text hash element.id in
  let hash = number hash element.x in
  let hash = number hash element.y in
  let hash = number hash element.width in
  let hash = number hash element.height in
  let hash = number hash element.angle in
  mix hash element.version

let placements elements = Array.fold_left placement 17 elements

let element hash (element : Element.t) =
  let hash = placement hash element in
  let hash = text hash (Option.value element.index ~default:"") in
  let hash = mix hash element.version_nonce in
  let hash = mix hash (Bool.to_int element.is_deleted) in
  let hash = mix hash element.stroke_width in
  let hash = mix hash (Element.roundness_code element.roundness) in
  let hash = text hash element.background_color in
  let hash = Array.fold_left text hash element.group_ids in
  Array.fold_left (fun hash { Point.x; y } -> number (number hash x) y) hash element.points

let scene elements = Array.fold_left element 17 elements
