(* The boundary: the input is a JS object, and a step's output is a JS array or a string. *)
type js_input = {
  seed : int;
  salt : int;
  commands : int;
  groups : int;
  distinct : int;
  disabled : int;
  blank : bool;
  pinned : bool;
  filter : string;
  filtering : bool;
  loop : bool;
  vim : bool;
  keyboard_only : bool; [@mel.as "keyboardOnly"]
  controlled : bool;
  controlled_search : bool; [@mel.as "controlledSearch"]
  recall : int;
  length : int;
  steps : int;
  script : string array;
  stride : int;
  detail : bool;
}

type js_output

external js_output : 'a -> js_output = "%identity"

let input_of
    { seed; salt; commands; groups; distinct; disabled; blank; pinned; filter; filtering; loop; vim; keyboard_only;
      controlled; controlled_search; recall; length; steps; script; stride; detail } : Program.input =
  { seed; salt; commands; groups; distinct; disabled; blank; pinned; filter; filtering; loop; vim; keyboard_only;
    controlled; controlled_search; recall; length; steps; script; stride; detail }

let output_of : Program.output -> js_output = function
  | Row
      { op; typed; items; footer; selected; is_active; is_empty; scroll_top; rendered; selects; changes; hash } ->
    js_output
      ( op, typed, items, footer, Js.Null.fromOption selected, is_active, is_empty, scroll_top, rendered, selects,
        changes, hash )
  | Html html -> js_output html

let run input = Array.map output_of (Program.run (input_of input))
