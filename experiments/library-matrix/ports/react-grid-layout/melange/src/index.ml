(* The boundary: the input is a JS object, and a step's output is a JS array or a string. *)
open Program

type js_input = {
  seed : int;
  salt : int;
  tiles : int;
  columns : int array;
  width : int;
  row_height : float; [@mel.as "rowHeight"]
  margin : float * float;
  padding : (float * float) Js.null;
  height : int Js.null;
  compactors : string array;
  constraints : string;
  step : float;
  strategy : string;
  rtl : bool;
  bounded : bool;
  scroll : bool;
  handles : int;
  statics : int;
  variety : int;
  wild : bool;
  fractions : bool;
  prefix : string;
  ticks : int;
  reach : int;
  steps : int;
  script : string array;
  stride : int;
  detail : bool;
}

type js_output

external js_output : 'a -> js_output = "%identity"

let input_of
    { seed; salt; tiles; columns; width; row_height; margin; padding; height; compactors; constraints; step;
      strategy; rtl; bounded; scroll; handles; statics; variety; wild; fractions; prefix; ticks; reach; steps;
      script; stride; detail } : input =
  { seed; salt; tiles; columns; width; row_height; margin; compactors; constraints; step; strategy; rtl; bounded;
    scroll; handles; statics; variety; wild; fractions; prefix; ticks; reach; steps; script; stride; detail;
    padding = Js.Null.toOption padding;
    height = Js.Null.toOption height }

let output_of = function
  | Row { op; tiles; items; children; height; log; hash } ->
    js_output (op, tiles, items, children, height, log.tiles, log.styled, log.changes, log.events, hash)
  | Html html -> js_output html
  | Error message -> js_output ("error", message)

let run input = Array.map output_of (Program.run (input_of input))
