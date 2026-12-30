(* What a schema is made from. *)

type whitespace = Pre | Normal

type attribute = {
  default : Json.t option;  (** An attribute without a default is required. *)
  validate : string option;  (** The allowed type names, separated by [|]. *)
}

type node = {
  content : string;
  marks : string option;
  group : string;
  inline : bool;
  atom : bool;
  attributes : attribute Name_map.t;
  code : bool;
  whitespace : whitespace option;
  defining_as_context : bool;
  defining_for_content : bool;
  defining : bool;
  isolating : bool;
  linebreak_replacement : bool;
}

type mark = {
  attributes : attribute Name_map.t;
  inclusive : bool;
  excludes : string option;
  group : string;
}

let attribute ?default ?validate () = { default; validate }

let node ?(content = "") ?marks ?(group = "") ?(inline = false) ?(atom = false) ?(attributes = [])
    ?(code = false) ?whitespace ?(defining_as_context = false) ?(defining_for_content = false)
    ?(defining = false) ?(isolating = false) ?(linebreak_replacement = false) () =
  {
    content;
    marks;
    group;
    inline;
    atom;
    attributes = Name_map.of_list attributes;
    code;
    whitespace;
    defining_as_context;
    defining_for_content;
    defining;
    isolating;
    linebreak_replacement;
  }

let mark ?(attributes = []) ?(inclusive = true) ?excludes ?(group = "") () =
  { attributes = Name_map.of_list attributes; inclusive; excludes; group }
