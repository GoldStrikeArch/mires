(** Width of a character and whether it joins the one before it. *)
type t

val none : t
(** There is no character to join. *)

val create : int -> preceding:t -> t
val width : t -> int
val should_join : t -> bool
