(* The types of documents and schemas, which refer to each other, and what can be read off them. *)

type attrs = Json.fields

type node = { node_type : node_type; attrs : attrs; marks : mark array; body : body }
and body = Text of Text.t | Children of fragment

(* The persistent list of a node's children. [size] counts the positions in it. *)
and fragment = { nodes : node array; size : int }
and mark = { mark_type : mark_type; mark_attrs : attrs }

and node_type = {
  name : string;
  spec : Spec.node;
  schema : schema Lazy.t;
  attributes : Attributes.t;
  default_attrs : attrs option;
  groups : string array;
  is_text : bool;
  is_block : bool;
  (* The schema fills these in when all types exist. *)
  mutable content_match : content_match;
  mutable inline_content : bool;
  mutable allowed_marks : mark_type array option;  (** None for all. *)
}

and mark_type = {
  mark_name : string;
  rank : int;
  mark_spec : Spec.mark;
  mark_attributes : Attributes.t;
  instance : mark option Lazy.t;  (** Shared by all marks without attributes of their own. *)
  mutable excluded : mark_type array;
}

(* A state of the automaton that a content expression compiles to. *)
and content_match = {
  valid_end : bool;
  mutable edges : edge array;
  wrappings : (node_type * node_type array option) Dynarray.t;
}

and edge = { accepts : node_type; next : content_match }

and schema = {
  node_types : node_type Name_map.t;
  mark_types : mark_type Name_map.t;
  top_type : node_type;
  text_type : node_type;
  linebreak_replacement : node_type option;
      (** The inline leaf that stands for a line break in nodes that do not keep newlines. *)
}

let empty_fragment = { nodes = [||]; size = 0 }

(* The marks of all nodes without any. Two empty arrays are not the same to JS. *)
let no_marks : mark array = [||]

(* The match of all types without content: they are leaves. *)
let empty_match = { valid_end = true; edges = [||]; wrappings = Dynarray.create () }
let schema_of ty = Lazy.force ty.schema
let is_inline ty = not ty.is_block
let is_textblock ty = ty.is_block && ty.inline_content
let is_leaf ty = ty.content_match == empty_match
let is_atom ty = is_leaf ty || ty.spec.atom
let has_required_attrs ty = Attributes.has_required ty.attributes

(* Whether a node of this type can be made up to fill required content. *)
let is_generatable ty = not (ty.is_text || has_required_attrs ty)

let whitespace ty =
  match ty.spec.whitespace with Some whitespace -> whitespace | None -> if ty.spec.code then Pre else Normal

let content node = match node.body with Children content -> content | Text _ -> empty_fragment

let node_size node =
  match node.body with
  | Text text -> Text.length text
  | Children content -> if is_leaf node.node_type then 1 else 2 + content.size
