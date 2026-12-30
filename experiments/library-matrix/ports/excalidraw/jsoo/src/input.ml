(* One input of the corpus. *)

type t = {
  seed : int;
  shapes : int;
  steps : int;
  spread : float;
  marquee : float;
  moves : int;
  prefix : string;
  weights : int array;
  detail : bool;
}
