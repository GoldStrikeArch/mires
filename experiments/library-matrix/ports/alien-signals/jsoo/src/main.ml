open Js_of_ocaml

class type input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method width : int Js.readonly_prop
  method layers : int Js.readonly_prop
  method scopes : int Js.readonly_prop
  method effects : int Js.readonly_prop
  method steps : int Js.readonly_prop
  method writes : int Js.readonly_prop
  method churn : int Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let run (input : input Js.t) =
  Program.run
    { seed = input##.seed; salt = input##.salt; width = input##.width; layers = input##.layers;
      scopes = input##.scopes; effects = input##.effects; steps = input##.steps;
      writes = input##.writes; churn = input##.churn; detail = Js.to_bool input##.detail }
  |> Array.map Js.array
  |> Js.array

let () = Js.export "run" (Js.wrap_callback run)
