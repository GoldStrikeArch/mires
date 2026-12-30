(* diff/index.js and diff/children.js, plus getDomSibling, which they share with the render queue. *)
open Vnode

type ref_update = { node_ref : node_ref; node : Host.node option; owner : Vnode.t }

(* What is left to do once the whole tree is in place, newest first. *)
type commit = { mutable components : component list; mutable refs : ref_update list }

let new_commit () = { components = []; refs = [] }

let fragment_definition =
  {
    is_class = false;
    initial_state = Fun.id;
    render = (fun _ -> Empty);
    should_update = None;
    did_mount = None;
    did_update = None;
    will_unmount = None;
    state_from_error = None;
    did_catch = None;
  }

let no_type : unit Type.Id.t = Type.Id.make ()
let nothing = Dynamic.Dynamic (no_type, ())

(* The first DOM node of the children from [index] on, or of what follows the component. *)
let rec first_dom vnode index =
  if index < Array.length vnode.children then
    match vnode.children.(index) with
    | Some { dom = Some _ as dom; _ } -> dom
    | _ -> first_dom vnode (index + 1)
  else if is_dom vnode then None
  else dom_sibling vnode

and dom_sibling vnode = Option.bind vnode.parent (fun parent -> first_dom parent (vnode.index + 1))

let is_attached node = Option.is_some (Host.parent_node node)

let detach_ref attach (owner : Vnode.t) =
  match Option.bind owner.dom Host.state with
  | None -> ()
  | Some state -> (
      let attachment = state.attachment in
      state.attachment <- None;
      match attachment with
      | None -> ()
      | Some (With_cleanup cleanup) -> cleanup ()
      | Some Plain -> ignore (attach None))

(* Attaches a ref to [node], or detaches it from the element of its old [owner]. *)
let apply_ref ?owner node_ref node (vnode : Vnode.t) =
  try
    match (node_ref, node) with
    | Object cell, _ -> cell := node
    | Callback attach, Some element ->
        let attachment =
          match attach node with Some cleanup -> Host.With_cleanup cleanup | None -> Host.Plain
        in
        (Props.state_or_default element).attachment <- Some attachment
    | Callback attach, None -> Option.iter (detach_ref attach) owner
  with error -> options.catch_error error vnode.parent

let rec unmount ?(skip_remove = false) (vnode : Vnode.t) (parent : Vnode.t) =
  options.on_unmount vnode;
  (match vnode.node_ref with
  | Some (Object { contents = Some _ as node }) when not (same_dom node vnode.dom) -> ()
  | Some node_ref -> apply_ref node_ref None parent ~owner:vnode
  | None -> ());
  Option.iter
    (fun component ->
      (try Option.iter (fun will_unmount -> will_unmount component) component.own_will_unmount
       with error -> options.catch_error error parent.parent);
      component.parent_dom <- None;
      component.global_context <- None)
    vnode.component;
  let skip_children = is_dom vnode || skip_remove in
  Array.iter (Option.iter (fun child -> unmount child parent ~skip_remove:skip_children)) vnode.children;
  if not skip_remove then Option.iter (fun dom -> if is_attached dom then Host.remove dom) vnode.dom;
  vnode.dom <- None;
  vnode.component <- None;
  vnode.parent <- None

let same_type a b =
  match (a.kind, b.kind) with
  | Element a, Element b -> String.equal a.tag b.tag
  | Component a, Component b -> a.definition == b.definition
  | Text_node _, Text_node _ | Fragment _, Fragment _ -> true
  | _ -> false

let is_match child = function
  | Some old -> (not old.matched) && same_key child.key old.key && same_type child old
  | None -> false

let find_matching_index child old_children skewed_index remaining =
  let length = Array.length old_children in
  let matches index = index < length && is_match child old_children.(index) in
  let rec search_down index =
    if index < 0 then search_up (max (skewed_index + 1) 0)
    else if matches index then index
    else search_down (index - 1)
  and search_up index = if index >= length then -1 else if matches index then index else search_up (index + 1) in
  let in_range = skewed_index >= 0 && skewed_index < length in
  match if in_range then old_children.(skewed_index) else None with
  | None when in_range && Option.is_none child.key -> skewed_index
  | candidate when is_match child candidate -> skewed_index
  | candidate ->
      let is_free = match candidate with Some old -> not old.matched | None -> false in
      if remaining > if is_free then 1 else 0 then search_down (skewed_index - 1) else -1

(* Marks every matched child outside the longest increasing subsequence of old indices. *)
let mark_moves children =
  let length = Array.length children in
  let tails = Array.make length 0 in
  let tail_count = ref 0 in
  let rec position index low high =
    if low >= high then low
    else
      let middle = (low + high) / 2 in
      if tails.(middle) < index then position index (middle + 1) high else position index low middle
  in
  let lis_length = function
    | Some { lis_candidate = true; index; _ } ->
        let position = position index 0 !tail_count in
        tails.(position) <- index;
        tail_count := max !tail_count (position + 1);
        position + 1
    | _ -> 0
  in
  let lis_lengths = Array.map lis_length children in
  let remaining = ref !tail_count in
  for i = length - 1 downto 0 do
    match (children.(i), lis_lengths.(i)) with
    | Some child, length when length > 0 -> if length = !remaining then decr remaining else child.insert <- true
    | _ -> ()
  done

let to_vnode = function
  | Empty -> None
  | Text text -> Some (create (Text_node text))
  | List _ as children -> Some (create (Fragment children))
  | Node vnode when vnode.depth > 0 -> Some (duplicate vnode)
  | Node vnode -> Some vnode

let construct_new_children parent rendered old_children old_dom =
  let new_length = Array.length rendered and old_length = Array.length old_children in
  let remaining = ref old_length and skew = ref 0 and moved = ref false in
  let place i (child : Vnode.t) =
    let skewed_index = i + !skew in
    child.parent <- Some parent;
    child.depth <- parent.depth + 1;
    let matching = find_matching_index child old_children skewed_index !remaining in
    (* Holds the index of the matching old child until [diff_children] has read it. *)
    child.index <- matching;
    let old = if matching = -1 then None else old_children.(matching) in
    if matching <> -1 then decr remaining;
    Option.iter (fun old -> old.matched <- true) old;
    match old with
    | Some { original; _ } when original <> 0 ->
        child.lis_candidate <- true;
        let distance = matching - skewed_index in
        (* A neighbour recentres the next search; anything farther is a reorder. *)
        if abs distance <= 1 then skew := !skew + distance
        else (
          skew := !skew - compare distance 0;
          moved := true)
    | _ ->
        if matching = -1 then skew := !skew + compare old_length new_length;
        if is_dom child then child.insert <- true
  in
  let children =
    Array.mapi
      (fun i child ->
        let child = to_vnode child in
        Option.iter (place i) child;
        child)
      rendered
  in
  parent.children <- children;
  if !moved then mark_moves children;
  if !remaining = 0 then old_dom
  else
    Array.fold_left
      (fun old_dom old ->
        match old with
        | Some old when not old.matched ->
            let old_dom = if same_dom old.dom old_dom then dom_sibling old else old_dom in
            unmount old old;
            old_dom
        | _ -> old_dom)
      old_dom old_children

let rec skip_comments = function
  | Some node when Host.is_comment node -> skip_comments (Host.next_sibling node)
  | node -> node

let rec skip_own_comments = function
  | Some node when Host.is_comment node && not (String.starts_with ~prefix:"$s" (Host.data node)) ->
      skip_own_comments (Host.next_sibling node)
  | node -> node

let rec insert (vnode : Vnode.t) old_dom parent_dom is_mounting =
  match vnode.dom with
  | Some dom when is_dom vnode ->
      let attached = function Some node when not (is_attached node) -> None | node -> node in
      let old_dom =
        match (old_dom, attached old_dom) with Some _, None -> attached (dom_sibling vnode) | _, node -> node
      in
      if not (same_dom vnode.dom (skip_comments old_dom)) then
        if (not is_mounting) && Host.can_move parent_dom && is_attached dom then
          Host.move_before parent_dom dom old_dom
        else Host.insert_before parent_dom dom old_dom;
      skip_own_comments (Host.next_sibling dom)
  | _ ->
      Array.fold_left
        (fun old_dom child ->
          match child with
          | Some child ->
              child.parent <- Some vnode;
              insert child old_dom parent_dom false
          | None -> old_dom)
        old_dom vnode.children

let adopt_children vnode = Array.iter (Option.iter (fun child -> child.parent <- Some vnode)) vnode.children

let rec mark_as_force (vnode : Vnode.t) =
  Option.iter (fun component -> component.force <- true) vnode.component;
  Array.iter (Option.iter mark_as_force) vnode.children

let take_state_callbacks component =
  let callbacks = List.map (fun callback -> Call callback) component.state_callbacks in
  component.render_callbacks <- callbacks @ component.render_callbacks;
  component.state_callbacks <- []

let add_callback component callback = component.render_callbacks <- callback :: component.render_callbacks

let enqueue_callbacks component commit =
  if not (List.is_empty component.render_callbacks) then commit.components <- component :: commit.components

let instantiate definition props context =
  let state = definition.initial_state props in
  {
    definition;
    props;
    state;
    next_state = state;
    context;
    global_context = Some context;
    vnode = None;
    parent_dom = None;
    processing_exception = false;
    pending_error = false;
    force = false;
    dirty = true;
    render_callbacks = [];
    state_callbacks = [];
    hooks = None;
    own_should_update = definition.should_update;
    own_will_unmount = definition.will_unmount;
    child_context = None;
    subscribe = None;
  }

(* Function components render again while they set state during render. *)
let render component vnode =
  let rec attempt remaining =
    component.dirty <- false;
    options.on_render vnode;
    component.state <- component.next_state;
    let rendered =
      match vnode.kind with Fragment content -> content | _ -> component.definition.render component
    in
    if component.dirty && remaining > 1 then attempt (remaining - 1) else rendered
  in
  attempt (if component.definition.is_class then 1 else 25)

(* Leaves a vnode whose diff failed in a state from which a boundary can render again. *)
let recover (vnode : Vnode.t) (old : Vnode.t option) =
  vnode.original <- 0;
  vnode.dom <- Option.bind old (fun old -> old.dom);
  if Array.length vnode.children = 0 then
    vnode.children <- Option.fold old ~none:[||] ~some:(fun old -> old.children);
  adopt_children vnode;
  mark_as_force vnode;
  match old with
  | Some { component = Some component; _ } when not (Option.equal ( == ) component.vnode (Some vnode)) ->
      vnode.component <- Some component;
      component.vnode <- Some vnode
  | _ -> ()

let diff_text (old : Vnode.t option) text parent_dom =
  match old with
  | Some { dom = Some dom; kind = Text_node old_text; _ } ->
      (* Preact reads the falsy "" as "no old props", so an empty text is written again. *)
      if (not (String.equal old_text text)) || String.equal old_text "" then Host.set_data dom text;
      dom
  | _ -> Host.create_text parent_dom text

let same_value a b =
  match (a, b) with
  | Host.Null, Host.Null -> true
  | String a, String b -> String.equal a b
  | Int a, Int b -> Int.equal a b
  | Bool a, Bool b -> Bool.equal a b
  | Style a, Style b -> a == b
  | Handler a, Handler b -> a == b
  | _ -> false

let same_ref a b =
  match (a, b) with
  | None, None -> true
  | Some (Object a), Some (Object b) -> a == b
  | Some (Callback a), Some (Callback b) -> a == b
  | _ -> false

let update_ref (vnode : Vnode.t) (old : Vnode.t option) commit =
  let old_ref = Option.bind old (fun old -> old.node_ref) in
  if not (same_ref old_ref vnode.node_ref) then (
    Option.iter (fun node_ref -> apply_ref node_ref None vnode ?owner:old) old_ref;
    Option.iter
      (fun node_ref -> commit.refs <- { node_ref; node = vnode.dom; owner = vnode } :: commit.refs)
      vnode.node_ref)

let rec diff_children parent_dom rendered parent old_parent context namespace commit old_dom =
  let old_children = Option.fold old_parent ~none:[||] ~some:(fun old -> old.children) in
  let rendered = match rendered with List children -> children | child -> [| child |] in
  let first_child_dom = ref None in
  let old_dom = ref (construct_new_children parent rendered old_children old_dom) in
  let diff_child i (child : Vnode.t) =
    let old = if child.index = -1 then None else old_children.(child.index) in
    child.index <- i;
    let next = diff parent_dom child old context namespace commit !old_dom in
    update_ref child old commit;
    if Option.is_none !first_child_dom then first_child_dom := child.dom;

    let is_dom = is_dom child in
    (* A component that starts at [old_dom] is in place; its diff may have unmounted that node. *)
    let is_in_place =
      child.original <> 0
      && Option.is_some !old_dom
      && same_dom !old_dom (Option.bind old (fun old -> old.dom))
      && not is_dom
    in
    if child.insert && not is_in_place then
      let is_mounting = Option.fold old ~none:true ~some:(fun old -> old.original = 0) in
      old_dom := insert child !old_dom parent_dom is_mounting
    else if not is_dom then old_dom := next
    else Option.iter (fun dom -> old_dom := Host.next_sibling dom) child.dom;

    (* The old vnode's DOM is stale from here on, hide it from [dom_sibling]. *)
    (match old with
    | Some ({ parent = Some _; _ } as old) ->
        old.parent <- None;
        old.dom <- None
    | _ -> ());
    child.insert <- false;
    child.lis_candidate <- false
  in
  Array.iteri (fun i child -> Option.iter (diff_child i) child) parent.children;
  parent.dom <- !first_child_dom;
  !old_dom

and diff parent_dom (vnode : Vnode.t) old context namespace commit old_dom =
  options.on_diff vnode;
  let next_dom =
    match vnode.kind with
    | Text_node text ->
        vnode.dom <- Some (diff_text old text parent_dom);
        vnode.dom
    | Element { tag; attributes; content } ->
        vnode.dom <-
          Some (diff_element parent_dom vnode old tag attributes content context namespace commit);
        vnode.dom
    | Fragment _ | Component _ -> (
        let committed = commit.components in
        try diff_component parent_dom vnode old context namespace commit old_dom
        with error ->
          commit.components <- committed;
          recover vnode old;
          options.catch_error error vnode.parent;
          old_dom)
  in
  options.on_diffed vnode;
  next_dom

and diff_component parent_dom vnode old context namespace commit old_dom =
  let definition, props =
    match vnode.kind with
    | Component { definition; props } -> (definition, props)
    | _ -> (fragment_definition, nothing)
  in
  let mounted = Option.bind old (fun (old : Vnode.t) -> Option.map (fun known -> (old, known)) old.component) in
  let component =
    match mounted with
    | Some (_, component) ->
        if component.pending_error then component.processing_exception <- true;
        component
    | None -> instantiate definition props context
  in
  vnode.component <- Some component;
  component.vnode <- Some vnode;
  let keeps_output (old : Vnode.t) =
    (vnode.original = old.original && not component.dirty)
    || (not component.force)
       && Option.fold component.own_should_update ~none:false ~some:(fun should_update ->
              not (should_update component props component.next_state))
  in
  match mounted with
  | Some (old, _) when keeps_output old ->
      if vnode.original <> old.original then (
        component.props <- props;
        component.state <- component.next_state;
        component.dirty <- false);
      vnode.dom <- old.dom;
      vnode.children <- old.children;
      adopt_children vnode;
      take_state_callbacks component;
      enqueue_callbacks component commit;
      dom_sibling old
  | _ ->
      (if Option.is_some mounted then
         let { props; state; _ } = component in
         Option.iter
           (fun did_update -> add_callback component (Call (fun () -> did_update component props state)))
           definition.did_update
       else
         Option.iter
           (fun did_mount -> add_callback component (Call (fun () -> did_mount component)))
           definition.did_mount);
      component.context <- context;
      component.props <- props;
      component.parent_dom <- Some parent_dom;
      component.force <- false;
      let rendered = render component vnode in
      if definition.is_class then take_state_callbacks component;
      component.state <- component.next_state;
      let context =
        match component.child_context with
        | Some (id, provider) -> Int_map.add id provider context
        | None -> context
      in
      let rendered =
        match rendered with Node { kind = Fragment content; key = None; _ } -> content | child -> child
      in
      let next_dom = diff_children parent_dom rendered vnode old context namespace commit old_dom in
      enqueue_callbacks component commit;
      if component.processing_exception then (
        component.processing_exception <- false;
        component.pending_error <- false);
      next_dom

and diff_element parent_dom vnode (old : Vnode.t option) tag attributes content context namespace commit =
  let namespace = if String.equal tag "svg" then Props.Svg else namespace in
  let dom =
    match old with
    | Some { dom = Some dom; _ } -> dom
    | _ -> Host.create_element parent_dom (Props.uri namespace) tag
  in
  let old_attributes =
    match old with Some { kind = Element { attributes; _ }; _ } -> attributes | _ -> []
  in
  let set name value old = Props.set_property dom name value old namespace in
  List.iter
    (fun (name, value) -> if Option.is_none (Props.find name attributes) then set name Null (Some value))
    old_attributes;
  let update_unless_input (name, value) =
    match name with
    | "value" | "checked" -> ()
    | _ -> (
        match Props.find name old_attributes with
        | Some old when same_value old value -> ()
        | old -> set name value old)
  in
  List.iter update_unless_input attributes;

  let first_dom = Option.bind old (fun old -> first_dom old 0) in
  ignore (diff_children dom content vnode old context namespace commit first_dom);

  (match Props.find "value" attributes with
  | None | Some Null -> ()
  | Some value ->
      if not (same_value value (String (Host.value dom))) then
        set "value" value (Props.find "value" old_attributes));
  (match Props.find "checked" attributes with
  | None | Some Null -> ()
  | Some value ->
      if not (same_value value (Bool (Host.checked dom))) then
        set "checked" value (Props.find "checked" old_attributes));
  dom

let parent_of (component : component) = Option.bind component.vnode (fun vnode -> vnode.parent)

let commit_root { components; refs } root =
  List.iter (fun { node_ref; node; owner } -> apply_ref node_ref node owner) (List.rev refs);
  let components = List.rev components in
  options.on_commit root components;
  List.iter
    (fun component ->
      try
        let callbacks = List.rev component.render_callbacks in
        component.render_callbacks <- [];
        List.iter (function Call run -> run () | Layout_effect _ -> ()) callbacks
      with error -> options.catch_error error (parent_of component))
    components
