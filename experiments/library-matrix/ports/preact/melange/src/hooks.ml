(* preact/hooks *)
open Vnode

let current_index = ref 0
let current_component : component option ref = ref None
let after_paint_effects : component Queue.t = Queue.create ()
let unmount_cleanups : effect_hook Queue.t = Queue.create ()

let invoke_cleanup hook =
  let cleanup = hook.cleanup in
  hook.cleanup <- None;
  Option.iter (fun cleanup -> cleanup ()) cleanup

let invoke_effect hook = hook.cleanup <- hook.run ()

let run_all effects =
  let effects = List.rev effects in
  List.iter invoke_cleanup effects;
  List.iter invoke_effect effects

(* The paint flush reports errors to the surviving component above. The render queue keeps them for
   that flush. *)
let flush_unmount_cleanups ~is_paint =
  let deferred = Queue.create () in
  let rec flush () =
    match Queue.take_opt unmount_cleanups with
    | None -> Queue.transfer deferred unmount_cleanups
    | Some hook ->
        (try invoke_cleanup hook
         with error ->
           if is_paint then
             let survivor = match hook.phase with Unmounted component -> component | _ -> None in
             options.catch_error error (Option.bind survivor (fun (component : component) -> component.vnode))
           else (
             hook.cleanup <- Some (fun () -> raise error);
             Queue.add hook deferred));
        flush ()
  in
  flush ()

let rec flush_after_paint_effects () =
  flush_unmount_cleanups ~is_paint:true;
  let rec flush () =
    match Queue.take_opt after_paint_effects with
    | None -> ()
    | Some component ->
        (match component with
        | { parent_dom = Some _; hooks = Some hooks; _ } -> (
            let effects = hooks.pending_effects in
            match run_all effects with
            | () -> hooks.pending_effects <- []
            | exception error ->
                hooks.pending_effects <- [];
                options.catch_error error (Diff.parent_of component))
        | _ -> ());
        flush ()
  in
  flush ();
  if not (Queue.is_empty unmount_cleanups) then flush_after_paint_effects ()

let after_paint queue_length =
  if queue_length = 1 then options.request_animation_frame flush_after_paint_effects

let before_render (vnode : Vnode.t) =
  (match vnode.component with
  | Some ({ hooks = Some hooks; _ } as component) ->
      (match !current_component with
      | Some current when current == component -> component.render_callbacks <- []
      | _ -> run_all hooks.pending_effects);
      hooks.pending_effects <- [];
      Dynarray.iter
        (function
          | Reducer { apply_next; _ } -> apply_next ()
          | Effect hook -> hook.pending_args <- None
          | Memo _ | Context _ -> ())
        hooks.slots
  | _ -> ());
  (* Set last: an effect flushed above can render another root. *)
  current_component := vnode.component;
  current_index := 0

let after_diff (vnode : Vnode.t) =
  (match vnode.component with
  | Some ({ hooks = Some hooks; _ } as component) ->
      if not (List.is_empty hooks.pending_effects) then (
        Queue.add component after_paint_effects;
        after_paint (Queue.length after_paint_effects));
      Dynarray.iter
        (function
          | Effect ({ pending_args = Some _ as args; _ } as hook) -> hook.args <- args
          | _ -> ())
        hooks.slots
  | _ -> ());
  current_component := None

let run_layout_effects component =
  let split = function Layout_effect hook -> Either.Left hook | callback -> Either.Right callback in
  let effects, calls = List.partition_map split component.render_callbacks in
  match run_all effects with
  | () -> component.render_callbacks <- calls
  (* Only this component skips its other effects; [commit_root] rethrows to its boundary. *)
  | exception error -> component.render_callbacks <- [ Call (fun () -> raise error) ]

(* The closest mounted component that errors of a deferred cleanup go to. *)
let rec surviving_parent = function
  | Some { component = Some ({ parent_dom = Some _; _ } as component); _ } -> Some component
  | Some { parent; _ } -> surviving_parent parent
  | None -> None

let before_unmount (vnode : Vnode.t) =
  match vnode.component with
  | Some ({ hooks = Some hooks; _ } as component) ->
      let failure = ref None in
      Dynarray.iter
        (function
          | Effect ({ phase = Passive; cleanup = Some _; _ } as hook) ->
              hook.phase <- Unmounted (surviving_parent vnode.parent);
              Queue.add hook unmount_cleanups;
              after_paint (Queue.length unmount_cleanups)
          | Effect hook -> ( try invoke_cleanup hook with error -> failure := Some error)
          | Reducer _ | Memo _ | Context _ -> ())
        hooks.slots;
      component.hooks <- None;
      Option.iter (fun error -> options.catch_error error (Diff.parent_of component)) !failure
  | _ -> ()

let () =
  options.flush_effects <- (fun () -> flush_unmount_cleanups ~is_paint:false);
  options.on_render <- before_render;
  options.on_diffed <- after_diff;
  options.on_commit <- (fun _ components -> List.iter run_layout_effects components);
  options.on_unmount <- before_unmount

exception Outside_render
exception Hook_order_changed

let get_component () = match !current_component with Some component -> component | None -> raise Outside_render

let hooks_of component =
  match component.hooks with
  | Some hooks -> hooks
  | None ->
      let hooks = { slots = Dynarray.create (); pending_effects = [] } in
      component.hooks <- Some hooks;
      hooks

(* The next hook; the first render creates it. *)
let get_hook component create =
  let { slots; _ } = hooks_of component and index = !current_index in
  incr current_index;
  if index = Dynarray.length slots then Dynarray.add_last slots (create ());
  Dynarray.get slots index

let same_args old args = Option.fold old ~none:false ~some:(fun old -> List.equal same_dep old args)

(* [shouldComponentUpdate] of a component with state hooks: batched updates can restore the original
   value. *)
let should_update (this : component) next_props _ =
  match this.hooks with
  | None -> true
  | Some { slots; _ } ->
      let updated_hook = ref false and should_update = ref (this.props != next_props) in
      Dynarray.iter
        (function
          | Reducer { pending; _ } -> (
              match pending () with
              | No_update -> ()
              | Same_value -> updated_hook := true
              | New_value ->
                  updated_hook := true;
                  should_update := true)
          | Effect _ | Memo _ | Context _ -> ())
        slots;
      (not !updated_hook) || !should_update

(* Each hook call that keeps a typed value names its slot, the identity of that type. *)
let slot = Type.Id.make

type ('state, 'action) reducer_state = {
  mutable reduce : 'state -> 'action -> 'state;
  mutable value : 'state;
  mutable next_value : 'state option;
  dispatch : 'action -> unit;
}

let make_reducer slot reduce initial_state component =
  let rec state = { reduce; value = initial_state; next_value = None; dispatch }
  and dispatch action =
    let current = Option.value state.next_value ~default:state.value in
    let next = state.reduce current action in
    if current != next then (
      state.next_value <- Some next;
      Component.set_state component Fun.id)
  in
  let apply_next () =
    Option.iter (fun next -> state.value <- next) state.next_value;
    state.next_value <- None
  and pending () =
    match state.next_value with
    | None -> No_update
    | Some next -> if state.value == next then Same_value else New_value
  in
  component.own_should_update <- Some should_update;
  Reducer { cell = Dynamic (slot, state); apply_next; pending }

let use_reducer slot reduce initial_state =
  let component = get_component () in
  match get_hook component (fun () -> make_reducer slot reduce initial_state component) with
  | Reducer { cell; _ } ->
      let state = Dynamic.project slot cell in
      state.reduce <- reduce;
      (state.value, state.dispatch)
  | _ -> raise Hook_order_changed

let use_state slot initial_state = use_reducer slot (fun state update -> update state) initial_state

let next_effect component phase =
  let create () = Effect { phase; run = Fun.const None; cleanup = None; args = None; pending_args = None } in
  match get_hook component create with Effect hook -> hook | _ -> raise Hook_order_changed

let use_effect args run =
  let component = get_component () in
  let hook = next_effect component Passive in
  if not (same_args hook.args args) then (
    hook.run <- run;
    hook.pending_args <- Some args;
    let hooks = hooks_of component in
    hooks.pending_effects <- hook :: hooks.pending_effects)

let use_layout_effect args run =
  let component = get_component () in
  let hook = next_effect component Layout in
  if not (same_args hook.args args) then (
    hook.run <- run;
    hook.pending_args <- Some args;
    Diff.add_callback component (Layout_effect hook))

type 'a memo = { mutable memo_args : dep list option; mutable memo : 'a option }

let use_memo slot args factory =
  let create () = Memo (Dynamic (slot, { memo_args = None; memo = None })) in
  match get_hook (get_component ()) create with
  | Memo cell -> (
      let state = Dynamic.project slot cell in
      match state.memo with
      | Some value when same_args state.memo_args args -> value
      | _ ->
          let value = factory () in
          state.memo <- Some value;
          state.memo_args <- Some args;
          value)
  | _ -> raise Hook_order_changed

let use_ref slot initial_value = use_memo slot [] (fun () -> ref initial_value)

let use_context (context : 'a Context.t) =
  let component = get_component () in
  let provider = Int_map.find_opt context.id component.context in
  match (provider, get_hook component (fun () -> Context { subscribed = false })) with
  | None, _ -> context.default
  | Some provider, Context state ->
      if not state.subscribed then (
        state.subscribed <- true;
        Option.iter (fun subscribe -> subscribe component) provider.subscribe);
      Context.value_of context provider
  | Some _, _ -> raise Hook_order_changed
