(* Zod's [defineLazyInternal]: a fact about a schema, computed on first read and then kept. *)

type 'a state = Unread | Reading | Known of 'a
type 'a t = { mutable state : 'a state; default : 'a; compute : unit -> 'a }

(* Whether the computation in progress read a fact that is itself being computed. *)
let broke = ref false
let make default compute = { state = Unread; default; compute }
let known value = { state = Known value; default = value; compute = (fun () -> value) }

(* A recursive read gives the default, and what was computed from it is not kept. *)
let get prop =
  match prop.state with
  | Known value -> value
  | Reading ->
      broke := true;
      prop.default
  | Unread ->
      prop.state <- Reading;
      let outer = !broke in
      broke := false;
      let value = prop.compute () in
      prop.state <- (if !broke then Unread else Known value);
      broke := !broke || outer;
      value
