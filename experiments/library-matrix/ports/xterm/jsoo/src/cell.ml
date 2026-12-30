(* A cell outside of a line. *)

open Host

type t = {
  mutable content : int;
  attributes : Attributes.t;
  mutable combined : Text.t;  (** Text of a cell for which [is_combined] holds. *)
}

(** Copies the attributes. *)
let create codepoint attributes =
  {
    content = codepoint lor (1 lsl Attributes.Content.width_shift);
    attributes = Attributes.copy attributes;
    combined = Text.empty;
  }

(** An empty cell of width 1. *)
let empty attributes = create 0 attributes

let is_combined t = t.content land Attributes.Content.is_combined <> 0
