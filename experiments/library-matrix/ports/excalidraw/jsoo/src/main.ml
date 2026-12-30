open Js_of_ocaml

let () = Js.export "run" (Js.wrap_callback (fun input -> Host.write (Program.run (Host.read input))))
