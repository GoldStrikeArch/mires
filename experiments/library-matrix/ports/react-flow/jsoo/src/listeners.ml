(* A set of listeners in insertion order: what the original does with a [Set] of functions. As in a
   [Set], a listener added during a walk is visited and a removed one is not. The listeners form a
   ring around [head], which is always live; a removed entry keeps its links, so that a walk that
   stands on it can go back to one that is live. *)

type entry = {
  callback : React.callback;
  mutable live : bool;
  mutable before : entry;
  mutable after : entry;
}

type t = { head : entry; mutable size : int }

let create () =
  let rec head = { callback = React.no_callback; live = true; before = head; after = head } in
  { head; size = 0 }

let size set = set.size

(* Every listener is a new function, so there is no equal one to look for. *)
let add set callback =
  let last = set.head.before in
  let entry = { callback; live = true; before = last; after = set.head } in
  last.after <- entry;
  set.head.before <- entry;
  set.size <- set.size + 1;
  entry

let remove set entry =
  if entry.live then begin
    entry.live <- false;
    entry.before.after <- entry.after;
    entry.after.before <- entry.before;
    set.size <- set.size - 1
  end

let rec following entry = if entry.live then entry.after else following entry.before

let notify set =
  let entry = ref (following set.head) in
  while !entry != set.head do
    React.call !entry.callback;
    entry := following !entry
  done
