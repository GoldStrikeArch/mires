(* The digest: node counts by type and a hash over everything the walk reports. *)

type t = {
  offsets : Offsets.t;
  mutable hash : int;
  mutable nodes : int;
  counts : int array;  (** By the ordinals of the node types. *)
}

(* 0x811c9dc5 as a signed 32-bit integer. *)
let create offsets =
  { offsets; hash = -2128831035; nodes = 0; counts = Array.make (Array.length Ast.type_names) 0 }

(* Integers have 32 bits here, and so does the product. *)
let mix d value = d.hash <- (d.hash lxor value) * 0x01000193
let two_32 = 4294967296.
let two_53 = 9007199254740992.

(* Mixes a whole number below 2^32. *)
let mix_word d value = mix d (int_of_float (if value >= 2147483648. then value -. two_32 else value))

let mix_text d text =
  let length = ref 0 in
  Text.iter_units
    (fun unit ->
      incr length;
      mix d unit)
    text;
  mix d (!length + 1)

let mix_optional mix_some d = function None -> mix d 0 | Some value -> mix_some d value
let mix_flag d flag = mix d (Bool.to_int flag)

(* Mixes a power-of-two scale, then 32-bit pieces: exact for every number a literal can be. *)
let mix_number d value =
  let rec mix_scaled scaled scale =
    if scaled >= two_53 then mix_scaled (scaled /. two_32) (scale + 1)
    else if scaled > 0. && scaled < 1. then mix_scaled (scaled *. two_32) (scale - 1)
    else
      let whole = Float.floor scaled in
      mix d scale;
      mix_word d (Float.floor (whole /. two_32));
      mix_word d (Float.rem whole two_32);
      if scaled <> whole then (
        let high = (scaled -. whole) *. two_32 in
        mix_word d (Float.floor high);
        mix_word d ((high -. Float.floor high) *. two_32))
  in
  if value = Float.infinity then mix d (-1) else mix_scaled value 0

let mix_literal d (literal : Ast.literal) =
  match literal with
  | Null -> mix d 0
  | Bool value ->
      mix d 1;
      mix_flag d value
  | Number value ->
      mix d 2;
      mix_number d value
  | String value ->
      mix d 3;
      mix_text d value
  | Big_int digits ->
      mix d 4;
      mix_text d digits
  | Regexp { pattern; flags; is_valid } ->
      mix d 5;
      mix_text d pattern;
      mix_text d flags;
      mix_flag d is_valid

let mix_span d ({ start; stop; loc; range } : Ast.span) =
  mix d (Offsets.utf16 d.offsets start);
  mix d (Offsets.utf16 d.offsets stop);
  Option.iter
    (fun ((first : Ast.position), (last : Ast.position)) ->
      mix d first.line;
      mix d first.column;
      mix d last.line;
      mix d last.column)
    loc;
  Option.iter
    (fun (start, stop) ->
      mix d (Offsets.utf16 d.offsets start);
      mix d (Offsets.utf16 d.offsets stop))
    range

let mix_list mix_item d items =
  mix d (List.length items);
  List.iter (mix_item d) items

let mix_tree d node =
  let rec mix_node d ({ desc; span } : Ast.node) =
    let ordinal = Ast.ordinal desc in
    d.nodes <- d.nodes + 1;
    d.counts.(ordinal) <- d.counts.(ordinal) + 1;
    mix d (ordinal + 1);
    mix_span d span;
    Ast.fields sink desc
  and sink : Ast.sink =
    {
      text = (fun _ text -> mix_text d text);
      optional_text = (fun _ text -> mix_optional mix_text d text);
      flag = (fun _ flag -> mix_flag d flag);
      child = (fun _ node -> mix_node d node);
      optional_child = (fun _ node -> mix_optional mix_node d node);
      list = (fun _ nodes -> mix_list mix_node d nodes);
      optional_list = (fun _ nodes -> mix_list (mix_optional mix_node) d nodes);
      literal = (fun literal -> mix_literal d literal);
    }
  in
  mix_node d node

let mix_comment d ({ is_block; text; span } : Ast.comment) =
  mix_flag d is_block;
  mix_span d span;
  mix_text d text

(* The node types that occur, with their counts. *)
let types d =
  Array.to_seq d.counts
  |> Seq.mapi (fun ordinal count -> (Ast.type_names.(ordinal), count))
  |> Seq.filter (fun (_, count) -> count > 0)
  |> List.of_seq
