(* The boundary: the input is a JS object, and a step's output is a JS array or a string. *)
open Js_of_ocaml

class type js_input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method commands : int Js.readonly_prop
  method groups : int Js.readonly_prop
  method distinct : int Js.readonly_prop
  method disabled : int Js.readonly_prop
  method blank : bool Js.t Js.readonly_prop
  method pinned : bool Js.t Js.readonly_prop
  method filter : Js.js_string Js.t Js.readonly_prop
  method filtering : bool Js.t Js.readonly_prop
  method loop : bool Js.t Js.readonly_prop
  method vim : bool Js.t Js.readonly_prop
  method keyboardOnly : bool Js.t Js.readonly_prop
  method controlled : bool Js.t Js.readonly_prop
  method controlledSearch : bool Js.t Js.readonly_prop
  method recall : int Js.readonly_prop
  method length : int Js.readonly_prop
  method steps : int Js.readonly_prop
  method script : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method stride : int Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let input_of (input : js_input Js.t) : Program.input =
  { seed = input##.seed;
    salt = input##.salt;
    commands = input##.commands;
    groups = input##.groups;
    distinct = input##.distinct;
    disabled = input##.disabled;
    blank = Js.to_bool input##.blank;
    pinned = Js.to_bool input##.pinned;
    filter = Js.to_string input##.filter;
    filtering = Js.to_bool input##.filtering;
    loop = Js.to_bool input##.loop;
    vim = Js.to_bool input##.vim;
    keyboard_only = Js.to_bool input##.keyboardOnly;
    controlled = Js.to_bool input##.controlled;
    controlled_search = Js.to_bool input##.controlledSearch;
    recall = input##.recall;
    length = input##.length;
    steps = input##.steps;
    script = Array.map Js.to_string (Js.to_array input##.script);
    stride = input##.stride;
    detail = Js.to_bool input##.detail }

let any = Js.Unsafe.inject

let output_of : Program.output -> Js.Unsafe.any = function
  | Row row ->
    any
      (Js.array
         [| any (Js.string row.op);
            any row.typed;
            any row.items;
            any row.footer;
            any (Js.Opt.option row.selected);
            any (Js.bool row.is_active);
            any (Js.bool row.is_empty);
            any (Js.float row.scroll_top);
            any row.rendered;
            any row.selects;
            any row.changes;
            any row.hash |])
  | Html html -> any html

let run input = Js.array (Array.map output_of (Program.run (input_of input)))
let () = Js.export "run" (Js.wrap_callback run)
