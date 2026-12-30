(* The parser of content expressions, such as [heading (paragraph | list)+]. *)

open Model

type t =
  | Choice of t array
  | Sequence of t array
  | Plus of t
  | Star of t
  | Optional of t
  | Range of { min : int; max : int option; inner : t }  (** [max] is None for an open range. *)
  | Name of node_type

type parser = {
  source : string;
  node_types : node_type Name_map.t;
  tokens : string array;
  mutable position : int;
  mutable inline : bool option;  (** Whether the names so far are inline nodes. *)
}

let is_word unit =
  let within first last = unit >= Char.code first && unit <= Char.code last in
  within 'a' 'z' || within 'A' 'Z' || within '0' '9' || unit = Char.code '_'

let is_space unit =
  match unit with
  | 0x20 | 0xa0 | 0x1680 | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000 | 0xfeff -> true
  | _ -> (unit >= 0x9 && unit <= 0xd) || (unit >= 0x2000 && unit <= 0x200a)

(* Words, and all other characters one by one, without the white space. *)
let tokenize source =
  let text = Text.of_string source in
  let length = Text.length text in
  let rec word_end i = if i < length && is_word (Text.unit_at text i) then word_end (i + 1) else i in
  let tokens = Dynarray.create () in
  let rec go i =
    if i < length then begin
      let stop = max (i + 1) (word_end i) in
      if not (is_space (Text.unit_at text i)) then Dynarray.add_last tokens (Text.to_string (Text.slice text i stop));
      go stop
    end
  in
  go 0;
  Dynarray.to_array tokens

let fail source message = Error.range "%s (in content expression '%s')" message source
let at_end parser = parser.position = Array.length parser.tokens
let next parser = if at_end parser then "undefined" else parser.tokens.(parser.position)
let advance parser = parser.position <- parser.position + 1

let eat parser token =
  let found = (not (at_end parser)) && String.equal (next parser) token in
  if found then advance parser;
  found

let single combine parts = if Dynarray.length parts = 1 then Dynarray.get parts 0 else combine (Dynarray.to_array parts)

let is_digits token = token <> "" && String.for_all (fun char -> char >= '0' && char <= '9') token

let parse_number parser =
  let token = next parser in
  if not (is_digits token) then fail parser.source (Printf.sprintf "Expected number, got '%s'" token);
  advance parser;
  int_of_string token

let parse_range parser inner =
  let min = parse_number parser in
  let max =
    if not (eat parser ",") then Some min
    else if String.equal (next parser) "}" then None
    else Some (parse_number parser)
  in
  if not (eat parser "}") then fail parser.source "Unclosed braced range";
  Range { min; max; inner }

let resolve_name parser name =
  match Name_map.find name parser.node_types with
  | Some ty -> [| ty |]
  | None ->
      let in_group ty = Array.exists (String.equal name) ty.groups in
      let types = Arrays.filter in_group (Name_map.values parser.node_types) in
      if Array.length types = 0 then fail parser.source (Printf.sprintf "No node type or group '%s' found" name);
      types

let parse_name parser =
  let token = next parser in
  if at_end parser || not (is_word (Text.unit_at (Text.of_string token) 0)) then
    fail parser.source (Printf.sprintf "Unexpected token '%s'" token);
  let name ty =
    let inline = is_inline ty in
    if Bool.equal inline (Option.value parser.inline ~default:inline) then parser.inline <- Some inline
    else fail parser.source "Mixing inline and block content";
    Name ty
  in
  let names = Dynarray.map name (Dynarray.of_array (resolve_name parser token)) in
  advance parser;
  single (fun names -> Choice names) names

let rec parse_choice parser =
  let options = Dynarray.of_array [| parse_sequence parser |] in
  while eat parser "|" do
    Dynarray.add_last options (parse_sequence parser)
  done;
  single (fun options -> Choice options) options

and parse_sequence parser =
  let parts = Dynarray.of_array [| parse_subscript parser |] in
  let continues () = match next parser with ")" | "|" -> false | _ -> not (at_end parser) in
  while continues () do
    Dynarray.add_last parts (parse_subscript parser)
  done;
  single (fun parts -> Sequence parts) parts

and parse_subscript parser =
  let rec subscripts expression =
    if eat parser "+" then subscripts (Plus expression)
    else if eat parser "*" then subscripts (Star expression)
    else if eat parser "?" then subscripts (Optional expression)
    else if eat parser "{" then subscripts (parse_range parser expression)
    else expression
  in
  subscripts (parse_atom parser)

and parse_atom parser =
  if eat parser "(" then begin
    let expression = parse_choice parser in
    if not (eat parser ")") then fail parser.source "Missing closing paren";
    expression
  end
  else parse_name parser

(* None for an empty expression. *)
let parse source node_types =
  let parser = { source; node_types; tokens = tokenize source; position = 0; inline = None } in
  if at_end parser then None
  else begin
    let expression = parse_choice parser in
    if not (at_end parser) then fail source "Unexpected trailing text";
    Some expression
  end
