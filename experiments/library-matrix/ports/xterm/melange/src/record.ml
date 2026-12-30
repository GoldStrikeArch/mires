(* A running hash and the replies of the terminal. *)

open Host

type t = {
  detail : bool;
  mutable hash : int;
  mutable reply_count : int;
  mutable replies : string list;  (** The newest first; kept with [detail] only. *)
}

let create ~detail = { detail; hash = 17; reply_count = 0; replies = [] }

(** Integers are 32 bits wide and wrap around. *)
let add record value = record.hash <- (record.hash * 31) + value

let add_bool record value = add record (if value then 1 else 0)

let add_text record text =
  for i = 0 to Text.length text - 1 do
    add record (Text.unit_at text i)
  done

let add_reply record reply =
  record.reply_count <- record.reply_count + 1;
  String.iter (fun char -> add record (Char.code char)) reply;
  if record.detail then record.replies <- reply :: record.replies
