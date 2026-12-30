(* The boundary: the input is a JS object, and a step's output is a JS array or a string. *)
open Js_of_ocaml
open Program

class type js_input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method tiles : int Js.readonly_prop
  method columns : int Js.js_array Js.t Js.readonly_prop
  method width : int Js.readonly_prop
  method rowHeight : float Js.readonly_prop
  method margin : float Js.js_array Js.t Js.readonly_prop
  method padding : float Js.js_array Js.t Js.opt Js.readonly_prop
  method height : int Js.opt Js.readonly_prop
  method compactors : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method constraints : Js.js_string Js.t Js.readonly_prop
  method step : float Js.readonly_prop
  method strategy : Js.js_string Js.t Js.readonly_prop
  method rtl : bool Js.t Js.readonly_prop
  method bounded : bool Js.t Js.readonly_prop
  method scroll : bool Js.t Js.readonly_prop
  method handles : int Js.readonly_prop
  method statics : int Js.readonly_prop
  method variety : int Js.readonly_prop
  method wild : bool Js.t Js.readonly_prop
  method fractions : bool Js.t Js.readonly_prop
  method prefix : Js.js_string Js.t Js.readonly_prop
  method ticks : int Js.readonly_prop
  method reach : int Js.readonly_prop
  method steps : int Js.readonly_prop
  method script : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method stride : int Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let pair values = match Js.to_array values with [| x; y |] -> (x, y) | _ -> invalid_arg "a pair is expected"
let strings values = Array.map Js.to_string (Js.to_array values)

let input_of (input : js_input Js.t) : input =
  { seed = input##.seed;
    salt = input##.salt;
    tiles = input##.tiles;
    columns = Js.to_array input##.columns;
    width = input##.width;
    row_height = input##.rowHeight;
    margin = pair input##.margin;
    padding = Option.map pair (Js.Opt.to_option input##.padding);
    height = Js.Opt.to_option input##.height;
    compactors = strings input##.compactors;
    constraints = Js.to_string input##.constraints;
    step = input##.step;
    strategy = Js.to_string input##.strategy;
    rtl = Js.to_bool input##.rtl;
    bounded = Js.to_bool input##.bounded;
    scroll = Js.to_bool input##.scroll;
    handles = input##.handles;
    statics = input##.statics;
    variety = input##.variety;
    wild = Js.to_bool input##.wild;
    fractions = Js.to_bool input##.fractions;
    prefix = Js.to_string input##.prefix;
    ticks = input##.ticks;
    reach = input##.reach;
    steps = input##.steps;
    script = strings input##.script;
    stride = input##.stride;
    detail = Js.to_bool input##.detail }

let any = Js.Unsafe.inject
let str text = any (Text.of_string text)

let output_of = function
  | Row { op; tiles; items; children; height; log; hash } ->
    any
      (Js.array
         [| str op;
            any tiles;
            any items;
            any children;
            any height;
            any log.tiles;
            any log.styled;
            any log.changes;
            any log.events;
            any hash |])
  | Html html -> any html
  | Error message -> any (Js.array [| str "error"; str message |])

let run input = Js.array (Array.map output_of (Program.run (input_of input)))
let () = Js.export "run" (Js.wrap_callback run)
