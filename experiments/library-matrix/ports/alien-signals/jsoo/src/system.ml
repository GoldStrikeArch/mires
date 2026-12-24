(* alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code.
   `unlink` and `check_dirty` live in signals.ml, with the callbacks they recurse into. *)

type kind = Signal | Computed | Effect | Scope

(* One record per node and one per link, as in the original. The four node shapes of `index.ts` are
   one record with a `kind`; fields of other kinds stay unused. An absent link is the constant
   constructor `Nil`, because `link option` would allocate a second block per link here. *)
type node = {
  kind : kind;
  mutable deps : link;
  mutable deps_tail : link;
  mutable subs : link;
  mutable subs_tail : link;
  mutable flags : int;
  mutable value : int; (* `currentValue` of a signal, `value` of a computed *)
  mutable pending_value : int;
  getter : unit -> int;
  fn : unit -> (unit -> unit) option;
  mutable cleanup : (unit -> unit) option;
}

and link =
  | Nil
  | Link of {
      mutable version : int;
      dep : node;
      sub : node;
      mutable prev_sub : link;
      mutable next_sub : link;
      mutable prev_dep : link;
      mutable next_dep : link;
    }

let mutable_ = 1
let watching = 2
let recursed_check = 4
let recursed = 8
let dirty = 16
let pending = 32
let has_child_effect = 64

let no_getter () = 0
let no_fn () = None

let make_node kind flags value getter fn =
  { kind; deps = Nil; deps_tail = Nil; subs = Nil; subs_tail = Nil; flags; value;
    pending_value = value; getter; fn; cleanup = None }

(* Stands for "no active subscriber" and for an empty queue slot. *)
let nobody = make_node Scope 0 0 no_getter no_fn

(* The module state of `index.ts`. *)
type state = {
  mutable cycle : int;
  mutable run_depth : int;
  mutable batch_depth : int;
  mutable notify_index : int;
  mutable queued_length : int;
  mutable active_sub : node;
  mutable queued : node array;
}

let state =
  { cycle = 0; run_depth = 0; batch_depth = 0; notify_index = 0; queued_length = 0;
    active_sub = nobody; queued = [||] }

let reset () =
  state.cycle <- 0;
  state.run_depth <- 0;
  state.batch_depth <- 0;
  state.notify_index <- 0;
  state.queued_length <- 0;
  state.active_sub <- nobody;
  state.queued <- Array.make 16 nobody

let enqueue index e =
  let size = Array.length state.queued in
  if index = size then begin
    let bigger = Array.make (size * 2) nobody in
    Array.blit state.queued 0 bigger 0 size;
    state.queued <- bigger
  end;
  state.queued.(index) <- e

(* Queues an effect and its watching ancestors; returns the index after the last one. *)
let rec enqueue_with_parents index e =
  enqueue index e;
  e.flags <- e.flags land lnot watching;
  match e.subs with
  | Link l when l.sub.flags land watching <> 0 -> enqueue_with_parents (index + 1) l.sub
  | _ -> index + 1

let notify e =
  let first = ref state.queued_length in
  let last = ref (enqueue_with_parents !first e) in
  state.queued_length <- !last;
  decr last;
  let queued = state.queued in
  while !first < !last do
    let left = queued.(!first) in
    queued.(!first) <- queued.(!last);
    queued.(!last) <- left;
    incr first;
    decr last
  done

let insert_link dep sub version prev_dep next_dep =
  let prev_sub = dep.subs_tail in
  let link = Link { version; dep; sub; prev_dep; next_dep; prev_sub; next_sub = Nil } in
  sub.deps_tail <- link;
  dep.subs_tail <- link;
  (match next_dep with Link next -> next.prev_dep <- link | Nil -> ());
  (match prev_dep with Link prev -> prev.next_dep <- link | Nil -> sub.deps <- link);
  match prev_sub with Link prev -> prev.next_sub <- link | Nil -> dep.subs <- link

let link dep sub version =
  let prev_dep = sub.deps_tail in
  match prev_dep with
  | Link prev when prev.dep == dep -> ()
  | _ -> (
    let next_dep = match prev_dep with Link prev -> prev.next_dep | Nil -> sub.deps in
    match next_dep with
    | Link next when next.dep == dep ->
      next.version <- version;
      sub.deps_tail <- next_dep
    | _ -> (
      match dep.subs_tail with
      | Link prev_sub when prev_sub.version = version && prev_sub.sub == sub -> ()
      | _ -> insert_link dep sub version prev_dep next_dep))

let rec is_valid_link check_link link =
  match link with
  | Nil -> false
  | Link l -> link == check_link || is_valid_link check_link l.prev_dep

let next_sub link = match link with Link l -> l.next_sub | Nil -> Nil

(* `next` is the pending sibling and `stack` the siblings of the levels above, as in the original;
   an absent link pops the stack. *)
let rec propagate link next stack inner_write =
  match link with
  | Link { sub; _ } -> (
    let flags = sub.flags in
    let flags =
      if flags land (recursed_check lor recursed lor dirty lor pending) = 0 then begin
        sub.flags <- (if inner_write then flags lor pending lor recursed else flags lor pending);
        flags
      end
      else if flags land (recursed_check lor recursed) = 0 then 0
      else if flags land recursed_check = 0 then begin
        sub.flags <- flags land lnot recursed lor pending;
        flags
      end
      else if flags land (dirty lor pending) = 0 && is_valid_link link sub.deps_tail then begin
        sub.flags <- flags lor (recursed lor pending);
        flags land mutable_
      end
      else 0
    in
    if flags land watching <> 0 then notify sub;
    match if flags land mutable_ <> 0 then sub.subs else Nil with
    | Link first as sub_subs -> (
      match first.next_sub with
      | Nil -> propagate sub_subs next stack inner_write
      | sibling -> propagate sub_subs sibling (next :: stack) inner_write)
    | Nil -> propagate next (next_sub next) stack inner_write)
  | Nil -> (
    match stack with
    | [] -> ()
    | value :: prev -> propagate value (next_sub value) prev inner_write)

let rec shallow_propagate link =
  match link with
  | Nil -> ()
  | Link { sub; next_sub; _ } ->
    let flags = sub.flags in
    if flags land (pending lor dirty) = pending then begin
      sub.flags <- flags lor dirty;
      if flags land (watching lor recursed_check) = watching then notify sub
    end;
    shallow_propagate next_sub
