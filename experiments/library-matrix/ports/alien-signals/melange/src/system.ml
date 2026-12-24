(* alien-signals 3.2.1 `system.ts`: the parts of the graph that never call user code.
   `unlink` and `check_dirty` live in signals.ml, with the callbacks they recurse into. *)

type kind = Signal | Computed | Effect | Scope

(* One record per node and one per link, as in the original. The four node shapes of `index.ts` are
   one record with a `kind`; fields of other kinds stay unused. Melange represents `link option`
   as the JS object or undefined, and `[@u]` keeps stored closures direct calls. *)
type node = {
  kind : kind;
  mutable deps : link option;
  mutable deps_tail : link option;
  mutable subs : link option;
  mutable subs_tail : link option;
  mutable flags : int;
  mutable value : int; (* `currentValue` of a signal, `value` of a computed *)
  mutable pending_value : int;
  getter : (unit -> int[@u]);
  fn : (unit -> (unit -> unit[@u]) option[@u]);
  mutable cleanup : (unit -> unit[@u]) option;
}

and link = {
  mutable version : int;
  dep : node;
  sub : node;
  mutable prev_sub : link option;
  mutable next_sub : link option;
  mutable prev_dep : link option;
  mutable next_dep : link option;
}

let mutable_ = 1 [@@mel.inline]
let watching = 2 [@@mel.inline]
let recursed_check = 4 [@@mel.inline]
let recursed = 8 [@@mel.inline]
let dirty = 16 [@@mel.inline]
let pending = 32 [@@mel.inline]
let has_child_effect = 64 [@@mel.inline]

(* `lnot` compiles to a function call, so the cleared bits are masks. *)
let not_watching = -3 [@@mel.inline]
let not_recursed_check = -5 [@@mel.inline]
let not_recursed = -9 [@@mel.inline]
let not_pending = -33 [@@mel.inline]

let no_getter = fun [@u] () -> 0
let no_fn = fun [@u] () -> None

let make_node kind flags value getter fn =
  { kind; deps = None; deps_tail = None; subs = None; subs_tail = None; flags; value;
    pending_value = value; getter; fn; cleanup = None }

(* The module state of `index.ts`. *)
type state = {
  mutable cycle : int;
  mutable run_depth : int;
  mutable batch_depth : int;
  mutable notify_index : int;
  mutable queued_length : int;
  mutable active_sub : node option;
  mutable queued : node option array;
}

let state =
  { cycle = 0; run_depth = 0; batch_depth = 0; notify_index = 0; queued_length = 0;
    active_sub = None; queued = [||] }

let reset () =
  state.cycle <- 0;
  state.run_depth <- 0;
  state.batch_depth <- 0;
  state.notify_index <- 0;
  state.queued_length <- 0;
  state.active_sub <- None;
  state.queued <- [||]

(* A JS array grows when the index is its length, as in the original. *)
let enqueue index e = Js.Array.unsafe_set state.queued index (Some e)

(* Queues an effect and its watching ancestors; returns the index after the last one. *)
let rec enqueue_with_parents index e =
  enqueue index e;
  e.flags <- e.flags land not_watching;
  match e.subs with
  | Some l when l.sub.flags land watching <> 0 -> enqueue_with_parents (index + 1) l.sub
  | _ -> index + 1

let notify e =
  let first = ref state.queued_length in
  let last = ref (enqueue_with_parents !first e) in
  state.queued_length <- !last;
  decr last;
  let queued = state.queued in
  while !first < !last do
    let left = Js.Array.unsafe_get queued !first in
    Js.Array.unsafe_set queued !first (Js.Array.unsafe_get queued !last);
    Js.Array.unsafe_set queued !last left;
    incr first;
    decr last
  done

let insert_link dep sub version prev_dep next_dep =
  let prev_sub = dep.subs_tail in
  let link = Some { version; dep; sub; prev_dep; next_dep; prev_sub; next_sub = None } in
  sub.deps_tail <- link;
  dep.subs_tail <- link;
  (match next_dep with Some next -> next.prev_dep <- link | None -> ());
  (match prev_dep with Some prev -> prev.next_dep <- link | None -> sub.deps <- link);
  match prev_sub with Some prev -> prev.next_sub <- link | None -> dep.subs <- link

let link dep sub version =
  let prev_dep = sub.deps_tail in
  match prev_dep with
  | Some prev when prev.dep == dep -> ()
  | _ -> (
    let next_dep = match prev_dep with Some prev -> prev.next_dep | None -> sub.deps in
    match next_dep with
    | Some next when next.dep == dep ->
      next.version <- version;
      sub.deps_tail <- next_dep
    | _ -> (
      match dep.subs_tail with
      | Some prev_sub when prev_sub.version = version && prev_sub.sub == sub -> ()
      | _ -> insert_link dep sub version prev_dep next_dep))

let rec is_valid_link check_link link =
  match link with
  | None -> false
  | Some l -> l == check_link || is_valid_link check_link l.prev_dep

let next_sub link = match link with Some l -> l.next_sub | None -> None

(* `next` is the pending sibling and `stack` the siblings of the levels above, as in the original;
   an absent link pops the stack. *)
let rec propagate link next stack inner_write =
  match link with
  | Some l -> (
    let sub = l.sub in
    let flags = sub.flags in
    let flags =
      if flags land (recursed_check lor recursed lor dirty lor pending) = 0 then begin
        sub.flags <- (if inner_write then flags lor pending lor recursed else flags lor pending);
        flags
      end
      else if flags land (recursed_check lor recursed) = 0 then 0
      else if flags land recursed_check = 0 then begin
        sub.flags <- flags land not_recursed lor pending;
        flags
      end
      else if flags land (dirty lor pending) = 0 && is_valid_link l sub.deps_tail then begin
        sub.flags <- flags lor (recursed lor pending);
        flags land mutable_
      end
      else 0
    in
    if flags land watching <> 0 then notify sub;
    match if flags land mutable_ <> 0 then sub.subs else None with
    | Some first as sub_subs -> (
      match first.next_sub with
      | None -> propagate sub_subs next stack inner_write
      | sibling -> propagate sub_subs sibling (next :: stack) inner_write)
    | None -> propagate next (next_sub next) stack inner_write)
  | None -> (
    match stack with
    | [] -> ()
    | value :: prev -> propagate value (next_sub value) prev inner_write)

let rec shallow_propagate link =
  match link with
  | None -> ()
  | Some { sub; next_sub; _ } ->
    let flags = sub.flags in
    if flags land (pending lor dirty) = pending then begin
      sub.flags <- flags lor dirty;
      if flags land (watching lor recursed_check) = watching then notify sub
    end;
    shallow_propagate next_sub
