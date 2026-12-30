(* create-element.js and the types of internal.d.ts. *)

module Int_map = Map.Make (Int)

type key = Id of int | Name of string
type cleanup = unit -> unit

type node_ref =
  | Object of Host.node option ref
  | Callback of (Host.node option -> cleanup option)

type attribute = Key of key | Ref of node_ref | Attr of string * Host.value
type attributes = (string * Host.value) list
type dep = Int of int | String of string | Bool of bool
type child = Empty | Text of string | Node of t | List of child array

and kind =
  | Text_node of string
  | Element of { tag : string; attributes : attributes; content : child }
  | Fragment of child
  | Component of { definition : definition; props : Dynamic.t }

and t = {
  mutable kind : kind;
  key : key option;
  node_ref : node_ref option;
  mutable children : t option array;
  mutable parent : t option;
  mutable depth : int;
  mutable dom : Host.node option;
  mutable component : component option;
  mutable original : int;  (* The same in copies of one vnode; 0 after a failed diff. *)
  mutable index : int;
  mutable insert : bool;
  mutable matched : bool;
  mutable lis_candidate : bool;
}

(* What a component's constructor and prototype hold. Function components only have [render]. *)
and definition = {
  is_class : bool;
  initial_state : Dynamic.t -> Dynamic.t;
  render : component -> child;
  should_update : should_update option;
  did_mount : (component -> unit) option;
  did_update : (component -> Dynamic.t -> Dynamic.t -> unit) option;
  will_unmount : (component -> unit) option;
  state_from_error : (Dynamic.t -> exn -> Dynamic.t) option;
  did_catch : (component -> exn -> unit) option;
}

and should_update = component -> Dynamic.t -> Dynamic.t -> bool

and component = {
  definition : definition;
  mutable props : Dynamic.t;
  mutable state : Dynamic.t;
  mutable next_state : Dynamic.t;
  mutable context : component Int_map.t;
  mutable global_context : component Int_map.t option;
  mutable vnode : t option;
  mutable parent_dom : Host.node option;
  mutable processing_exception : bool;
  mutable pending_error : bool;
  mutable force : bool;
  mutable dirty : bool;
  mutable render_callbacks : render_callback list;  (* Newest first. *)
  mutable state_callbacks : (unit -> unit) list;  (* Newest first. *)
  mutable hooks : hooks option;
  (* Instance members that contexts and hooks install or wrap. *)
  mutable own_should_update : should_update option;
  mutable own_will_unmount : (component -> unit) option;
  mutable child_context : (int * component) option;
  mutable subscribe : (component -> unit) option;
}

and render_callback = Call of (unit -> unit) | Layout_effect of effect_hook
and hooks = { slots : hook Dynarray.t; mutable pending_effects : effect_hook list (* Newest first. *) }

and hook =
  | Reducer of reducer
  | Effect of effect_hook
  | Memo of Dynamic.t
  | Context of { mutable subscribed : bool }

(* [cell] is the typed state of the hook, the functions are the renderer's view of it. *)
and reducer = { cell : Dynamic.t; apply_next : unit -> unit; pending : unit -> pending }
and pending = No_update | Same_value | New_value

and effect_hook = {
  mutable phase : phase;
  mutable run : unit -> cleanup option;
  mutable cleanup : cleanup option;
  mutable args : dep list option;
  mutable pending_args : dep list option;
}

(* An unmounted component's passive cleanup reports its errors to a surviving component. *)
and phase = Layout | Passive | Unmounted of component option

let same_key a b =
  match (a, b) with
  | None, None -> true
  | Some (Id a), Some (Id b) -> Int.equal a b
  | Some (Name a), Some (Name b) -> String.equal a b
  | _ -> false

let same_dep a b =
  match (a, b) with
  | Int a, Int b -> Int.equal a b
  | String a, String b -> String.equal a b
  | Bool a, Bool b -> Bool.equal a b
  | _ -> false

let same_dom = Option.equal Host.same_node
let is_dom vnode = match vnode.kind with Text_node _ | Element _ -> true | Fragment _ | Component _ -> false

(* options.js *)
type options = {
  mutable on_vnode : t -> unit;
  mutable on_root : child -> Host.node -> unit;
  mutable on_diff : t -> unit;
  mutable on_render : t -> unit;
  mutable on_diffed : t -> unit;
  mutable on_commit : t -> component list -> unit;
  mutable on_unmount : t -> unit;
  mutable flush_effects : unit -> unit;
  mutable on_event : Host.event -> Host.event;
  mutable catch_error : exn -> t option -> unit;
  mutable debounce_rendering : (unit -> unit) -> unit;
  mutable request_animation_frame : (unit -> unit) -> unit;
}

let options =
  {
    on_vnode = ignore;
    on_root = (fun _ _ -> ());
    on_diff = ignore;
    on_render = ignore;
    on_diffed = ignore;
    on_commit = (fun _ _ -> ());
    on_unmount = ignore;
    flush_effects = ignore;
    on_event = Fun.id;
    catch_error = (fun error _ -> raise error);
    debounce_rendering = (fun flush -> flush ());
    request_animation_frame = (fun flush -> flush ());
  }

let last_id = ref 0

let with_original original ?key ?node_ref kind =
  {
    kind;
    key;
    node_ref;
    children = [||];
    parent = None;
    depth = 0;
    dom = None;
    component = None;
    original;
    index = -1;
    insert = false;
    matched = false;
    lis_candidate = false;
  }

let create ?key ?node_ref kind =
  incr last_id;
  let vnode = with_original !last_id ?key ?node_ref kind in
  options.on_vnode vnode;
  vnode

(* A copy for a vnode that is already in use, with its own DOM and component. *)
let duplicate { kind; key; node_ref; original; _ } =
  if original = 0 then create ?key ?node_ref kind else with_original original ?key ?node_ref kind

(* [createElement] for DOM elements: splits the key and the ref from the props. *)
let h tag attributes content =
  let rec split key node_ref props = function
    | Key key :: rest -> split (Some key) node_ref props rest
    | Ref node_ref :: rest -> split key (Some node_ref) props rest
    | Attr (name, value) :: rest -> split key node_ref ((name, value) :: props) rest
    | [] -> (key, node_ref, List.rev props)
  in
  let key, node_ref, attributes = split None None [] attributes in
  Node (create ?key ?node_ref (Element { tag; attributes; content }))

let fragment ?key children = Node (create ?key (Fragment (List children)))
let text name value = Attr (name, Host.String value)
let class_name = text "className"
let on name handler = Attr (name, Host.Handler handler)
