(* component.js and diff/catch-error.js: components, state updates and the render queue. *)
open Vnode

let rerender_queue : component Queue.t = Queue.create ()
let rerender_count = ref 0
let depth (component : component) = Option.fold component.vnode ~none:0 ~some:(fun vnode -> vnode.depth)

let sort_queue () =
  let by_depth a b = Int.compare (depth a) (depth b) in
  let sorted = List.stable_sort by_depth (List.of_seq (Queue.to_seq rerender_queue)) in
  Queue.clear rerender_queue;
  List.iter (fun component -> Queue.add component rerender_queue) sorted

(* The first DOM node of a component is also that of the components around it. *)
let rec update_parent_dom (vnode : Vnode.t) =
  match vnode.parent with
  | Some ({ component = Some _; _ } as parent) ->
      let dom_of child = Option.bind child (fun (child : Vnode.t) -> child.dom) in
      parent.dom <- Array.find_map dom_of parent.children;
      update_parent_dom parent
  | _ -> ()

let render_component component (old : Vnode.t) parent_dom =
  let old_dom = old.dom and original = old.original in
  let commit = Diff.new_commit () in
  let vnode = { old with original = original + 1 } in
  options.on_vnode vnode;
  let context = Option.value component.global_context ~default:component.context in
  let start = match old_dom with None -> Diff.dom_sibling old | dom -> dom in
  ignore (Diff.diff parent_dom vnode (Some old) context (Props.namespace_of parent_dom) commit start);
  vnode.original <- original;
  Option.iter (fun parent -> parent.children.(vnode.index) <- Some vnode) vnode.parent;
  Diff.commit_root commit vnode;
  old.parent <- None;
  old.dom <- None;
  if not (same_dom vnode.dom old_dom) then update_parent_dom vnode

(* Flushes the queue in the order of depth, then of insertion. *)
let rec process () =
  let rec flush length =
    if not (Queue.is_empty rerender_queue) then (
      options.flush_effects ();
      if Queue.length rerender_queue > length then sort_queue ();
      let next = Queue.take_opt rerender_queue in
      let length = Queue.length rerender_queue in
      (match next with
      | Some ({ vnode = Some old; parent_dom = Some parent_dom; dirty = true; _ } as component) ->
          render_component component old parent_dom
      | _ -> ());
      flush length)
  in
  let reschedule () =
    rerender_count := Queue.length rerender_queue;
    if !rerender_count > 0 then options.debounce_rendering process
  in
  match flush 1 with
  | () -> reschedule ()
  | exception error ->
      reschedule ();
      raise error

let enqueue_render component =
  if not component.dirty then (
    component.dirty <- true;
    Queue.add component rerender_queue;
    incr rerender_count;
    if !rerender_count = 1 then options.debounce_rendering process)

let set_state ?callback component update =
  component.next_state <- update component.next_state;
  if Option.is_some component.vnode then (
    Option.iter
      (fun callback -> component.state_callbacks <- callback :: component.state_callbacks)
      callback;
    enqueue_render component)

let force_update ?callback component =
  if Option.is_some component.vnode then (
    component.force <- true;
    Option.iter (fun callback -> Diff.add_callback component (Call callback)) callback;
    enqueue_render component)

(* Offers the error to a boundary; true when one took it and is going to render again. *)
let handle_error component error =
  component.force <- true;
  let { state_from_error; did_catch; _ } = component.definition in
  Option.iter
    (fun state_from_error -> set_state component (fun state -> state_from_error state error))
    state_from_error;
  Option.iter (fun did_catch -> did_catch component error) did_catch;
  (Option.is_some state_from_error || Option.is_some did_catch) && component.dirty

let rec catch_error error = function
  | None ->
      rerender_count := 0;
      raise error
  | Some { component = Some ({ vnode = Some vnode; processing_exception = false; _ } as component); _ } -> (
      match handle_error component error with
      | true -> component.pending_error <- true
      | false -> catch_error error vnode.parent
      | exception error -> catch_error error vnode.parent)
  | Some vnode -> catch_error error vnode.parent

let () = options.catch_error <- catch_error

(* Typed definitions. A class names the types of a class component, so that its methods can call
   [set_state] on [this]. *)
type ('props, 'state) t = { props : 'props Type.Id.t; state : 'state Type.Id.t }

let declare () = { props = Type.Id.make (); state = Type.Id.make () }

let update ?callback this { state; _ } change =
  set_state ?callback this (fun value -> Dynamic (state, change (Dynamic.project state value)))

let define ?should_update ?did_mount ?did_update ?will_unmount ?state_from_error ?did_catch
    { props; state } ~initial_state ~render =
  let both value current = (Dynamic.project props value, Dynamic.project state current) in
  let should_update =
    Option.map
      (fun should_update (this : component) next_props next_state ->
        should_update (both this.props this.state) (both next_props next_state))
      should_update
  and did_update =
    Option.map
      (fun did_update (this : component) old_props old_state ->
        did_update (both old_props old_state) (both this.props this.state))
      did_update
  and state_from_error =
    Option.map
      (fun state_from_error value error : Dynamic.t ->
        Dynamic (state, state_from_error (Dynamic.project state value) error))
      state_from_error
  in
  let definition =
    {
      is_class = true;
      initial_state = (fun value -> Dynamic (state, initial_state (Dynamic.project props value)));
      render =
        (fun this -> render this (Dynamic.project props this.props) (Dynamic.project state this.state));
      should_update;
      did_mount;
      did_update;
      will_unmount;
      state_from_error;
      did_catch;
    }
  in
  fun ?key value -> Node (create ?key (Component { definition; props = Dynamic (props, value) }))

(* A function component; [render] gets the component itself, for trees that nest it. *)
let recursive render =
  let props = Type.Id.make () in
  let rec definition =
    {
      is_class = false;
      initial_state = (fun _ -> Diff.nothing);
      render = (fun (this : component) -> render make (Dynamic.project props this.props));
      should_update = None;
      did_mount = None;
      did_update = None;
      will_unmount = None;
      state_from_error = None;
      did_catch = None;
    }
  and make ?key value = Node (create ?key (Component { definition; props = Dynamic (props, value) })) in
  make

let functional render = recursive (fun _ props -> render props)
