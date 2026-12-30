(* [DCS params intermediates final payload ST]. *)

open Host

type handler = Text.t -> Params.t -> bool

type t = {
  handlers : handler String_handlers.t String_handlers.Table.t;
  mutable active : handler String_handlers.t;
  mutable params : Params.t;
}

let create () = { handlers = String_handlers.Table.create 8; active = []; params = Params.create () }
let register t identifier handler = String_handlers.register t.handlers identifier handler

let reset t =
  String_handlers.start t.active;
  t.active <- []

let hook t identifier params =
  reset t;
  match String_handlers.find t.handlers identifier with
  | [] -> ()
  | payloads ->
      t.active <- payloads;
      t.params <- Params.clone params;
      String_handlers.start payloads

let put t codepoints first last = String_handlers.put t.active codepoints first last

let unhook t success =
  String_handlers.finish t.active success (fun handler data -> handler data t.params);
  t.active <- []
