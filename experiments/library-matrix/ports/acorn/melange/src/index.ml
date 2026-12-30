(* The entry of the Melange port: reads the input object. *)

type input =
  < sources : string array
  ; sourceType : string
  ; ecmaVersion : int
  ; locations : bool
  ; ranges : bool
  ; comments : bool
  ; detail : bool >
  Js.t

let run (input : input) =
  Program.run
    {
      sources = Array.to_list input##sources;
      options =
        {
          ecma_version = Program.ecma_version input##ecmaVersion;
          in_module = String.equal input##sourceType "module";
          locations = input##locations;
          ranges = input##ranges;
          comments = input##comments;
        };
      detail = input##detail;
    }
