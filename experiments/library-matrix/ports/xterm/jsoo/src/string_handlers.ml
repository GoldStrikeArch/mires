(* The payload that OSC and DCS sequences share. Handlers return whether they handled the sequence; if not, the one
   registered before is asked. *)

open Host

module Table = Hashtbl.Make (struct
  include Int

  let hash value = value land max_int
end)

(** Longer payloads are dropped. *)
let payload_limit = 10_000_000

type 'handler payload = { handler : 'handler; mutable data : Text.t; mutable hit_limit : bool }

type 'handler t = 'handler payload list
(** The newest first. *)

let find (handlers : 'handler t Table.t) id = Option.value (Table.find_opt handlers id) ~default:[]

let register handlers id handler =
  Table.replace handlers id ({ handler; data = Text.empty; hit_limit = false } :: find handlers id)

let start_one payload =
  payload.data <- Text.empty;
  payload.hit_limit <- false

let start payloads = List.iter start_one payloads

let put_one text payload =
  if not payload.hit_limit then begin
    payload.data <- Text.append payload.data text;
    if Text.length payload.data > payload_limit then begin
      payload.data <- Text.empty;
      payload.hit_limit <- true
    end
  end

let codepoints_to_text codepoints first last =
  let text = ref Text.empty in
  for i = first to last - 1 do
    text := Text.append !text (Text.of_codepoint (I32.get codepoints i))
  done;
  !text

let put payloads codepoints first last = List.iter (put_one (codepoints_to_text codepoints first last)) payloads

(** Runs the handlers if the string ended well until one handles it. *)
let finish payloads success run =
  let finish_one is_open { handler; data; hit_limit } = is_open && not ((not hit_limit) && run handler data) in
  ignore (List.fold_left finish_one success payloads);
  start payloads
