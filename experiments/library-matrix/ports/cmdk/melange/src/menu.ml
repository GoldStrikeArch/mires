(* The state of a command menu, its scheduled work and the selection in the DOM. *)
let group = {|[cmdk-group=""]|}
let group_items = {|[cmdk-group-items=""]|}
let group_heading = {|[cmdk-group-heading=""]|}
let item = {|[cmdk-item=""]|}
let selected_item_selector = item ^ {|[aria-selected="true"]|}
let valid_item = item ^ {|:not([aria-disabled="true"])|}
let value_attribute = "data-value"

(* Rates a value and its keywords for a search. Zero hides the item. *)
type filter = Text.t -> Text.t -> Text.t array -> float

type options = {
  value : Text.t option; (* the selected value, if the application controls it *)
  on_value_change : Text.t -> unit;
  filter : filter option;
  should_filter : bool;
  loop : bool;
  disable_pointer_selection : bool;
  vim_bindings : bool;
}

type filtered = {
  mutable count : int;
  items : float Table.t; (* scores by item *)
  mutable groups : Id_set.t; (* the groups with a visible item *)
}

type state = {
  mutable search : Text.t;
  mutable value : Text.t option;
  mutable selected_item_id : string option;
  filtered : filtered;
}

type text = { value : Text.t; keywords : Text.t array }
type ids = { list : string; label : string; input : string }

(* Work for the next layout effect. There is one task of each kind at most. *)
type task = Select_first | Sort_rescored | Add_items | Remove_item | Scroll_to_selected | Scroll_on_mount | Report_selected

type t = {
  state : state;
  mutable options : options;
  ids : ids;
  mutable list : Page.element option;
  items : Id_set.t;
  groups : Id_set.t Table.t;
  texts : text Table.t;
  listeners : Listeners.t;
  mutable tasks : task Tasks.t;
  reschedule : unit -> unit;
}

let make (options : options) ids reschedule =
  let value = Some (Option.value options.value ~default:Text.empty) in
  let filtered = { count = 0; items = Table.create 16; groups = Id_set.create () } in
  { state = { search = Text.empty; value; selected_item_id = None; filtered };
    options;
    ids;
    list = None;
    items = Id_set.create ();
    groups = Table.create 16;
    texts = Table.create 16;
    listeners = Listeners.create ();
    tasks = Tasks.create ();
    reschedule }

let emit menu = Listeners.call menu.listeners

let schedule menu task run =
  Tasks.set menu.tasks task run;
  menu.reschedule ()

(* Also runs the tasks that a task adds. One that takes the place of a finished task is lost. *)
let run_tasks menu =
  Tasks.run menu.tasks;
  menu.tasks <- Tasks.create ()

(* The selection in the DOM *)

let selected_item menu = Option.bind menu.list (fun list -> Page.query list selected_item_selector)
let valid_items menu = Option.fold menu.list ~none:[||] ~some:(fun list -> Page.query_all list valid_item)

let scroll_to_selected menu =
  Option.iter
    (fun item ->
      let first = Option.bind (Page.parent_element item) Page.first_child in
      (* The first item of a group: the heading should be in view too. *)
      if Option.fold first ~none:false ~some:(Page.same item) then
        Option.iter Page.scroll_to_nearest
          (Option.bind (Page.closest item group) (fun group -> Page.query group group_heading));
      Page.scroll_to_nearest item)
    (selected_item menu)

let focus_input { ids; _ } =
  let is_ours element = Page.has_attribute element "cmdk-input" || Page.has_attribute element "cmdk-root" in
  if Option.fold (Page.active_element ()) ~none:false ~some:is_ours then
    match Page.element_by_id ids.input with
    | Some input -> Page.focus input
    | None -> Option.iter Page.focus (Page.element_by_id ids.list)

let set_value ?(scroll = true) menu value =
  let { state; _ } = menu in
  if not (Option.equal Text.equal state.value value) then begin
    state.value <- value;
    focus_input menu;
    schedule menu Report_selected (fun () ->
        state.selected_item_id <- Option.map Page.id (selected_item menu);
        emit menu);
    if scroll then schedule menu Scroll_to_selected (fun () -> scroll_to_selected menu);
    match menu.options with
    | { value = Some _; on_value_change; _ } -> on_value_change (Option.value value ~default:Text.empty)
    | _ -> emit menu
  end

let value_of item = Page.attribute item value_attribute

let select_first_item menu =
  let is_enabled item =
    match Page.attribute item "aria-disabled" with Some flag -> not (Text.equal flag Text.true_) | None -> true
  in
  let first = Order.find is_enabled (valid_items menu) in
  match Option.bind first value_of with
  | Some value when not (Text.is_empty value) -> set_value menu (Some value)
  | _ -> set_value menu None

(* Scores, filtering and order *)

let score { options; state; _ } value keywords =
  if Text.is_empty value then 0.
  else
    let rate = Option.value options.filter ~default:Score.command_score in
    rate value state.search keywords

let is_idle { state; options; _ } = Text.is_empty state.search || not options.should_filter
let score_of_id scores id = Option.value (Table.find_opt scores id) ~default:0.

let filter_items menu =
  let { state = { filtered; _ }; _ } = menu in
  if is_idle menu then filtered.count <- Id_set.length menu.items
  else begin
    filtered.groups <- Id_set.create ();
    let count = ref 0 in
    Id_set.iter
      (fun id ->
        let value = Option.fold (Table.find_opt menu.texts id) ~none:Text.empty ~some:(fun text -> text.value) in
        let keywords = Option.fold (Table.find_opt menu.texts id) ~none:[||] ~some:(fun text -> text.keywords) in
        let rank = score menu value keywords in
        Table.replace filtered.items id rank;
        if rank > 0. then incr count)
      menu.items;
    Table.iter
      (fun id items ->
        if Id_set.exists (fun item -> score_of_id filtered.items item > 0.) items then Id_set.add filtered.groups id)
      menu.groups;
    filtered.count <- !count
  end

(* Moves an item, or the child of a group that contains it, to the end of [parent]. *)
let move_to_end item parent =
  let is_child = Option.fold (Page.parent_element item) ~none:false ~some:(Page.same parent) in
  let moved = if is_child then Some item else Page.closest item (group_items ^ " > *") in
  Option.iter (Page.append_child parent) moved

let sort_items menu list =
  let scores = menu.state.filtered.items in
  let score_of item = score_of_id scores (Option.value (Page.id_attribute item) ~default:"") in
  let items = valid_items menu in
  Order.sort_descending score_of items;
  Array.iter (fun item -> move_to_end item (Option.value (Page.closest item group_items) ~default:list)) items

let sort_groups menu list =
  let ({ items = scores; groups = shown; _ } : filtered) = menu.state.filtered in
  let best id =
    let max = ref 0. in
    Option.iter
      (Id_set.iter (fun item -> max := Float.max (score_of_id scores item) !max))
      (Table.find_opt menu.groups id);
    !max
  in
  let groups = Id_set.map_to_array (fun id -> (id, best id)) shown in
  fun () ->
    Order.sort_descending snd groups;
    Array.iter
      (fun (id, _) ->
        let selector = String.concat "" [ group; "["; value_attribute; "=\""; Page.encode_uri_component id; "\"]" ] in
        Option.iter
          (fun element -> Option.iter (fun parent -> Page.append_child parent element) (Page.parent_element element))
          (Page.query list selector))
      groups

(* Moves the items into the order of their scores, and the groups into that of their best items. *)
let sort menu =
  match menu.list with
  | Some list when not (is_idle menu) ->
    let move_groups = sort_groups menu list in
    sort_items menu list;
    move_groups ()
  | _ -> ()

let set_search menu search =
  if not (Text.equal menu.state.search search) then begin
    menu.state.search <- search;
    filter_items menu;
    sort menu;
    schedule menu Select_first (fun () -> select_first_item menu);
    emit menu
  end

(* Items and groups *)

let set_text menu id value keywords =
  let known = Option.map (fun ({ value; _ } : text) -> value) (Table.find_opt menu.texts id) in
  match value with
  | Some value when not (Option.equal Text.equal known (Some value)) ->
    Table.replace menu.texts id { value; keywords };
    Table.replace menu.state.filtered.items id (score menu value keywords);
    schedule menu Sort_rescored (fun () ->
        sort menu;
        emit menu)
  | _ -> ()

let remove_item menu id () =
  Table.remove menu.texts id;
  Id_set.remove menu.items id;
  Table.remove menu.state.filtered.items id;
  let selected = selected_item menu in
  schedule menu Remove_item (fun () ->
      filter_items menu;
      if Option.equal String.equal (Option.bind selected Page.id_attribute) (Some id) then select_first_item menu;
      emit menu)

(* Returns the function that removes the item. *)
let add_item menu id group =
  Id_set.add menu.items id;
  Option.iter
    (fun group ->
      if not (Table.mem menu.groups group) then Table.replace menu.groups group (Id_set.create ());
      Option.iter (fun items -> Id_set.add items id) (Table.find_opt menu.groups group))
    group;
  schedule menu Add_items (fun () ->
      filter_items menu;
      sort menu;
      (match menu.state.value with
       | Some value when not (Text.is_empty value) -> ()
       | _ -> select_first_item menu);
      emit menu);
  remove_item menu id

let add_group menu id =
  if not (Table.mem menu.groups id) then Table.replace menu.groups id (Id_set.create ());
  fun () ->
    Table.remove menu.texts id;
    Table.remove menu.groups id

(* Keys *)

type direction = Next | Previous

let nth items index = if index >= 0 && index < Array.length items then Some items.(index) else None
let select_item menu item = Option.iter (fun item -> set_value menu (value_of item)) item

(* Counts the items and then queries them again, as cmdk does. *)
let select_end menu direction =
  let index = match direction with Next -> Array.length (valid_items menu) - 1 | Previous -> 0 in
  select_item menu (nth (valid_items menu) index)

let select_beside menu direction =
  let selected = selected_item menu in
  let items = valid_items menu in
  let is_selected item = Option.fold selected ~none:false ~some:(Page.same item) in
  let index = Order.find_index is_selected items + match direction with Next -> 1 | Previous -> -1 in
  let count = Array.length items in
  let index =
    if not menu.options.loop then index else if index < 0 then count - 1 else if index = count then 0 else index
  in
  select_item menu (nth items index)

let rec find_sibling element direction =
  let sibling =
    match direction with Next -> Page.next_sibling element | Previous -> Page.previous_sibling element
  in
  match sibling with
  | Some element when not (Page.matches element group) -> find_sibling element direction
  | sibling -> sibling

let rec item_beside_group element direction =
  Option.bind (find_sibling element direction) (fun group ->
      match Page.query group valid_item with None -> item_beside_group group direction | item -> item)

let select_in_next_group menu direction =
  let group = Option.bind (selected_item menu) (fun item -> Page.closest item group) in
  match Option.bind group (fun group -> item_beside_group group direction) with
  | None -> select_beside menu direction
  | item -> select_item menu item

let move menu event direction =
  Page.prevent_default event;
  if Page.meta_key event then select_end menu direction
  else if Page.alt_key event then select_in_next_group menu direction
  else select_beside menu direction

let on_key_down menu event =
  if not (Page.default_prevented event || Page.is_composing event) then
    let is_vim_key = menu.options.vim_bindings && Page.ctrl_key event in
    match Page.key event with
    | "n" | "j" when is_vim_key -> move menu event Next
    | "ArrowDown" -> move menu event Next
    | "p" | "k" when is_vim_key -> move menu event Previous
    | "ArrowUp" -> move menu event Previous
    | "Home" ->
      Page.prevent_default event;
      select_end menu Previous
    | "End" ->
      Page.prevent_default event;
      select_end menu Next
    | "Enter" ->
      Page.prevent_default event;
      Option.iter Page.send_select (selected_item menu)
    | _ -> ()
