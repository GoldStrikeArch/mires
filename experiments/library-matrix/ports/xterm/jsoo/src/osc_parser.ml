(* [OSC id ; payload ST]. *)

open Host

type handler = Text.t -> bool
type state = Start | Id | Payload of handler String_handlers.t | Abort

type t = {
  handlers : handler String_handlers.t String_handlers.Table.t;
  mutable state : state;
  mutable id : int;
}

let create () = { handlers = String_handlers.Table.create 8; state = Start; id = -1 }
let register t id handler = String_handlers.register t.handlers id handler

let clear t =
  t.id <- -1;
  t.state <- Start

let reset t =
  (match t.state with Payload payloads -> String_handlers.start payloads | Start | Id | Abort -> ());
  clear t

let start t =
  reset t;
  t.state <- Id

let start_payload t =
  let payloads = String_handlers.find t.handlers t.id in
  String_handlers.start payloads;
  t.state <- Payload payloads

let rec put t codepoints first last =
  match t.state with
  | Payload payloads when first < last -> String_handlers.put payloads codepoints first last
  | Id when first < last ->
      let code = I32.get codepoints first in
      if code = Char.code ';' then start_payload t
      else if code >= Char.code '0' && code <= Char.code '9' then
        t.id <- Params.append_digit (max t.id 0) (code - Char.code '0')
      else t.state <- Abort;
      put t codepoints (first + 1) last
  | Start | Id | Payload _ | Abort -> ()

let finish t success =
  (match t.state with Id -> start_payload t | Start | Payload _ | Abort -> ());
  (match t.state with
  | Payload payloads -> String_handlers.finish payloads success (fun handler data -> handler data)
  | Start | Id | Abort -> ());
  clear t
