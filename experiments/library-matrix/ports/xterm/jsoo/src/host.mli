(* The JavaScript host, as the shared core sees it. Every module except host.ml and the entry module (index.ml for
   Melange, main.ml for js_of_ocaml) is the same file in both ports. *)

(** Typed arrays of integers. Indexes are not checked. *)
module type INT_ARRAY = sig
  type t

  (** Filled with 0. *)
  val create : int -> t

  val length : t -> int
  val get : t -> int -> int
  val set : t -> int -> int -> unit

  (** [view a first last] shares the elements from [first] up to, but not including, [last]. *)
  val view : t -> int -> int -> t

  (** [copy a length] copies the first [length] elements. *)
  val copy : t -> int -> t

  (** [blit source target position] copies all of [source]. *)
  val blit : t -> t -> int -> unit

  (** [fill a value first last] *)
  val fill : t -> int -> int -> int -> unit
end

module U8 : INT_ARRAY
module I32 : INT_ARRAY

(** JavaScript strings. Lengths and indexes count UTF-16 code units. *)
module Text : sig
  type t

  val empty : t

  (** From and to an ASCII string. *)
  val of_string : string -> t

  val to_string : t -> string
  val of_codepoint : int -> t
  val length : t -> int
  val unit_at : t -> int -> int
  val codepoint_at : t -> int -> int
  val append : t -> t -> t
  val sub : t -> int -> int -> t
  val compare : t -> t -> int
  val trim : t -> t
  val index_opt : t -> char -> int option
  val split_on_char : char -> t -> t list
  val starts_with : prefix:string -> t -> bool
end

(** One input of the corpus, read in place. *)
module Input : sig
  type t

  val cols : t -> int
  val rows : t -> int
  val scrollback : t -> int
  val reflow_cursor_line : t -> bool
  val encoding : t -> string
  val writes : t -> Text.t array
  val split : t -> int
  val repeat : t -> int
  val sizes : t -> (int * int) array
  val salt : t -> int
  val schedule : t -> string array
  val bytes : t -> int
  val chunk : t -> int
  val resize_every : t -> int
  val detail : t -> bool
end

(** The result, built from plain JavaScript values. *)
module Result : sig
  type t

  val int : int -> t
  val bool : bool -> t
  val text : Text.t -> t
  val array : t list -> t
  val obj : (string * t) list -> t
end
