(** The rows a write has touched, for a renderer. *)
type t = { mutable first : int; mutable last : int }

let create () = { first = 0; last = 0 }

let clear rows y =
  rows.first <- y;
  rows.last <- y

let mark rows y = if y < rows.first then rows.first <- y else if y > rows.last then rows.last <- y

let mark_range rows first last =
  rows.first <- min rows.first (min first last);
  rows.last <- max rows.last (max first last)
