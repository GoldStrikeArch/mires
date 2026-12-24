(* alien-signals 3.2.1 `index.ts` (signal, computed, effect, effectScope, startBatch, endBatch) with
   `unlink` and `checkDirty` of `system.ts`, which call back into it.
   `match f () with exception e -> ...` stands for the original's try/finally without the closures
   that Fun.protect would allocate per call. *)
open System

let run_cleanup e cleanup =
  e.cleanup <- None;
  let prev_sub = state.active_sub in
  state.active_sub <- None;
  match (cleanup () [@u]) with
  | () -> state.active_sub <- prev_sub
  | exception exn ->
    state.active_sub <- prev_sub;
    raise exn

(* Removes `link` from both lists and returns the next dependency of `sub`. *)
let rec unlink link sub =
  match link with
  | None -> None
  | Some { dep; prev_dep; next_dep; next_sub; prev_sub; _ } ->
    (match next_dep with
    | Some next -> next.prev_dep <- prev_dep
    | None -> sub.deps_tail <- prev_dep);
    (match prev_dep with
    | Some prev -> prev.next_dep <- next_dep
    | None -> sub.deps <- next_dep);
    (match next_sub with
    | Some next -> next.prev_sub <- prev_sub
    | None -> dep.subs_tail <- prev_sub);
    (match prev_sub with
    | Some prev -> prev.next_sub <- next_sub
    | None -> (
      dep.subs <- next_sub;
      match next_sub with None -> unwatched dep | Some _ -> ()));
    next_dep

and unwatched node =
  match node.kind with
  | Computed -> (
    match node.deps_tail with
    | None -> ()
    | tail ->
      node.flags <- mutable_ lor dirty;
      dispose_deps_in_reverse tail node)
  | Signal -> ()
  | Effect -> dispose_effect node
  | Scope -> dispose_scope node

and dispose_deps_in_reverse link sub =
  match link with
  | None -> ()
  | Some { prev_dep; _ } ->
    ignore (unlink link sub);
    dispose_deps_in_reverse prev_dep sub

and dispose_scope node =
  node.flags <- 0;
  dispose_deps_in_reverse node.deps_tail node;
  match node.subs with
  | Some l as link -> ignore (unlink link l.sub)
  | None -> ()

and dispose_effect e =
  dispose_scope e;
  match e.cleanup with Some cleanup -> run_cleanup e cleanup | None -> ()

let rec purge_from link sub =
  match link with None -> () | Some _ -> purge_from (unlink link sub) sub

let purge_deps sub =
  purge_from (match sub.deps_tail with Some tail -> tail.next_dep | None -> sub.deps) sub

(* The dispose-children-first walk that update_computed and run share. *)
let rec dispose_child_effects link node =
  match link with
  | None -> ()
  | Some { dep; prev_dep; _ } ->
    (match dep.kind with
    | Effect | Scope -> ignore (unlink link node)
    | Signal | Computed -> ());
    dispose_child_effects prev_dep node

let finish_tracking sub prev_sub =
  state.active_sub <- prev_sub;
  sub.flags <- sub.flags land not_recursed_check

let update_computed c =
  if c.flags land has_child_effect <> 0 then dispose_child_effects c.deps_tail c;
  c.deps_tail <- None;
  c.flags <- mutable_ lor recursed_check;
  let prev_sub = state.active_sub in
  state.active_sub <- Some c;
  state.cycle <- state.cycle + 1;
  let old_value = c.value in
  match (c.getter () [@u]) with
  | value ->
    c.value <- value;
    finish_tracking c prev_sub;
    purge_deps c;
    old_value <> value
  | exception exn ->
    finish_tracking c prev_sub;
    purge_deps c;
    raise exn

let update_signal s =
  s.flags <- mutable_;
  let old_value = s.value in
  s.value <- s.pending_value;
  old_value <> s.value

let update node =
  match node.kind with
  | Computed -> update_computed node
  | Signal -> update_signal node
  | Effect | Scope ->
    node.flags <- mutable_;
    true

let update_and_shallow_propagate node =
  let subs = node.subs in
  let changed = update node in
  if changed then (
    match subs with
    | Some { next_sub = Some _; _ } -> shallow_propagate subs
    | _ -> ());
  changed

let next_dep link = match link with Some l -> l.next_dep | None -> None

let check_dirty start start_sub =
  let link = ref start and sub = ref start_sub in
  let stack = ref [] and check_depth = ref 0 in
  let is_dirty = ref false and running = ref true in
  while !running do
    match !link with
    | None -> running := false
    | Some { dep; next_dep = sibling; _ } -> (
      let flags = dep.flags in
      let descend =
        if !sub.flags land dirty <> 0 then begin
          is_dirty := true;
          None
        end
        else if flags land (mutable_ lor dirty) = mutable_ lor dirty then begin
          if update_and_shallow_propagate dep then is_dirty := true;
          None
        end
        else if flags land (mutable_ lor pending) = mutable_ lor pending then dep.deps
        else None
      in
      match descend with
      | Some _ ->
        stack := !link :: !stack;
        link := descend;
        sub := dep;
        incr check_depth
      | None -> (
        match if !is_dirty then None else sibling with
        | Some _ as next -> link := next
        | None ->
          let unwinding = ref true in
          while !unwinding do
            match !stack with
            | (Some { sub = parent; next_dep; _ } as value) :: prev when !check_depth > 0 ->
              decr check_depth;
              link := value;
              stack := prev;
              if !is_dirty && update_and_shallow_propagate !sub then sub := parent
              else begin
                if !is_dirty then is_dirty := false
                else !sub.flags <- !sub.flags land not_pending;
                sub := parent;
                match next_dep with
                | Some _ ->
                  link := next_dep;
                  unwinding := false
                | None -> ()
              end
            | _ ->
              unwinding := false;
              running := false
          done))
  done;
  !is_dirty && !sub.flags <> 0

let is_stale node flags =
  flags land dirty <> 0 || (flags land pending <> 0 && check_dirty node.deps node)

let execute e =
  e.deps_tail <- None;
  e.flags <- watching lor recursed_check;
  let prev_sub = state.active_sub in
  state.active_sub <- Some e;
  state.cycle <- state.cycle + 1;
  state.run_depth <- state.run_depth + 1;
  match (e.fn () [@u]) with
  | cleanup ->
    e.cleanup <- cleanup;
    state.run_depth <- state.run_depth - 1;
    finish_tracking e prev_sub;
    purge_deps e
  | exception exn ->
    state.run_depth <- state.run_depth - 1;
    finish_tracking e prev_sub;
    purge_deps e;
    raise exn

let run e =
  let flags = e.flags in
  if is_stale e flags then begin
    if flags land has_child_effect <> 0 then dispose_child_effects e.deps_tail e;
    match e.cleanup with
    | Some cleanup ->
      run_cleanup e cleanup;
      if e.flags <> 0 then execute e
    | None -> execute e
  end
  else
    match e.deps with
    | Some _ -> e.flags <- watching lor (flags land has_child_effect)
    | None -> ()

let dequeue () =
  let index = state.notify_index in
  let e = Js.Array.unsafe_get state.queued index in
  Js.Array.unsafe_set state.queued index None;
  state.notify_index <- index + 1;
  e

let finish_flush () =
  while state.notify_index < state.queued_length do
    match dequeue () with
    | Some e -> e.flags <- e.flags lor watching lor recursed
    | None -> ()
  done;
  state.notify_index <- 0;
  state.queued_length <- 0

let drain () =
  while state.notify_index < state.queued_length do
    match dequeue () with Some e -> run e | None -> ()
  done

let flush () =
  match drain () with
  | () -> finish_flush ()
  | exception exn ->
    finish_flush ();
    raise exn

let start_batch () = state.batch_depth <- state.batch_depth + 1

let end_batch () =
  state.batch_depth <- state.batch_depth - 1;
  if state.batch_depth = 0 then flush ()

let track node =
  match state.active_sub with Some sub -> link node sub state.cycle | None -> ()

let read_computed c =
  let flags = c.flags in
  if is_stale c flags then begin
    if update_computed c then shallow_propagate c.subs
  end
  else if flags land pending <> 0 then c.flags <- flags land not_pending
  else if flags = 0 then begin
    c.flags <- mutable_ lor recursed_check;
    let prev_sub = state.active_sub in
    state.active_sub <- Some c;
    match (c.getter () [@u]) with
    | value ->
      c.value <- value;
      finish_tracking c prev_sub
    | exception exn ->
      finish_tracking c prev_sub;
      raise exn
  end;
  track c;
  c.value

let read_signal s =
  if s.flags land dirty <> 0 && update_signal s then shallow_propagate s.subs;
  track s;
  s.value

let write_signal s value =
  if s.pending_value <> value then begin
    s.pending_value <- value;
    s.flags <- mutable_ lor dirty;
    match s.subs with
    | Some { next_sub; _ } as subs ->
      propagate subs next_sub [] (state.run_depth <> 0);
      if state.batch_depth = 0 then flush ()
    | None -> ()
  end

(* npm's one bound function with an optional argument is a typed pair here. *)
type signal = { read : (unit -> int[@u]); write : (int -> unit[@u]) }

let signal value =
  let s = make_node Signal mutable_ value no_getter no_fn in
  { read = (fun [@u] () -> read_signal s); write = (fun [@u] value -> write_signal s value) }

let computed getter =
  let c = make_node Computed 0 0 getter no_fn in
  fun [@u] () -> read_computed c

let adopt child parent =
  match parent with
  | Some parent ->
    link child parent 0;
    parent.flags <- parent.flags lor has_child_effect
  | None -> ()

(* `effect` is a keyword since OCaml 5.3. *)
let effect_ fn =
  let e = make_node Effect (watching lor recursed_check) 0 no_getter fn in
  let prev_sub = state.active_sub in
  state.active_sub <- Some e;
  adopt e prev_sub;
  state.run_depth <- state.run_depth + 1;
  (match (e.fn () [@u]) with
  | cleanup ->
    e.cleanup <- cleanup;
    state.run_depth <- state.run_depth - 1;
    finish_tracking e prev_sub
  | exception exn ->
    state.run_depth <- state.run_depth - 1;
    finish_tracking e prev_sub;
    raise exn);
  fun [@u] () -> dispose_effect e

let effect_scope fn =
  let e = make_node Scope mutable_ 0 no_getter no_fn in
  let prev_sub = state.active_sub in
  state.active_sub <- Some e;
  adopt e prev_sub;
  (match (fn () [@u]) with
  | () -> state.active_sub <- prev_sub
  | exception exn ->
    state.active_sub <- prev_sub;
    raise exn);
  fun [@u] () -> dispose_scope e
