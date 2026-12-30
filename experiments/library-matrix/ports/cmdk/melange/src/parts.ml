(* The parts of a command menu: input, list, items, groups, separator and the empty message. *)
open Command

type group = { id : string; force_mount : bool }

let group_context : group React.context = React.create_context ()

(* Whether every item and group shows, whatever its score is. *)
let shows_all (menu : Menu.t) (state : Menu.state) ~force_mount =
  force_mount || (not menu.options.should_filter) || Text.is_empty state.search

type item_props = {
  value : Text.t option;
  keywords : Text.t array;
  disabled : bool;
  on_select : Text.t -> unit;
  children : React.element;
}

let select_event = "cmdk-item-select"

let item =
  React.component (fun { value; keywords; disabled; on_select; children } ->
      let id = use_radix_id () in
      let element = Page.use_node_ref () in
      let group = React.use_context group_context in
      let menu = use_menu () in
      let latest_on_select = use_as_ref on_select in
      let force_mount = Option.fold group ~none:false ~some:(fun group -> group.force_mount) in
      React.use_layout_effect
        (fun () ->
          if force_mount then None else Some (Menu.add_item menu id (Option.map (fun { id; _ } -> id) group)))
        [| React.dep force_mount |];
      let text = match value with Some _ -> value | None -> React.text_of children in
      let current = use_value id element text element keywords in
      (* Absent while nothing is selected, so that every item renders when the selection comes back. *)
      let selected =
        use_optional_state (fun { value; _ } ->
            match value with
            | Some selected when not (Text.is_empty selected) ->
              Some (Option.fold (React.current current) ~none:false ~some:(Text.equal selected))
            | _ -> None)
      in
      let render =
        use_command_state (fun state ->
            shows_all menu state ~force_mount || Menu.score_of_id state.filtered.items id > 0.)
      in
      let select () = Menu.set_value menu (React.current current) ~scroll:false in
      let choose () =
        select ();
        React.current latest_on_select (Option.value (React.current current) ~default:Text.empty)
      in
      React.use_effect
        (fun () ->
          match Page.node_of element with
          | Some element when not disabled ->
            let listener = Page.listener choose in
            Page.listen element select_event listener;
            Some (fun () -> Page.unlisten element select_event listener)
          | _ -> None)
        [| React.dep render; React.dep on_select; React.dep disabled |];
      if render then
        let ignores_pointer = disabled || menu.options.disable_pointer_selection in
        Elements.item ~ref:element ~id ~disabled
          ~selected:(Option.value selected ~default:false)
          ~on_pointer_move:(if ignores_pointer then None else Some select)
          ~on_click:(if disabled then None else Some choose)
          children
      else React.null)

type group_props = {
  heading : React.element option;
  force_mount : bool;
  class_name : string;
  children : React.element;
}

let group =
  React.component (fun ({ heading; force_mount; class_name; children } : group_props) ->
      let id = use_radix_id () in
      let element = Page.use_node_ref () in
      let heading_element = Page.use_node_ref () in
      let heading_id = use_radix_id () in
      let menu = use_menu () in
      let render =
        use_command_state (fun state ->
            shows_all menu state ~force_mount || Id_set.mem state.filtered.groups id)
      in
      React.use_layout_effect (fun () -> Some (Menu.add_group menu id)) [||];
      let text = Option.bind heading React.text_of in
      ignore (use_value id element text heading_element [||]);
      let group = React.use_memo (fun () -> { id; force_mount }) [| React.dep force_mount |] in
      let heading_box = Option.map (Elements.group_heading ~ref:heading_element ~id:heading_id) heading in
      let labelled_by = Option.map (fun _ -> heading_id) heading in
      Elements.group ~ref:element ~class_name ~hidden:(not render) ~heading:heading_box
        (Elements.group_items ~labelled_by (React.provide group_context group children)))

type separator_props = { always_render : bool }

let separator =
  React.component (fun { always_render } ->
      let render = use_command_state (fun { search; _ } -> Text.is_empty search) in
      if always_render || render then Elements.separator () else React.null)

type input_props = {
  value : Text.t option;
  on_value_change : Text.t -> unit;
  placeholder : string;
  auto_focus : bool;
}

let input =
  React.component (fun { value; on_value_change; placeholder; auto_focus } ->
      let menu = use_menu () in
      let search = use_command_state (fun { search; _ } -> search) in
      let active = use_optional_state (fun { selected_item_id; _ } -> selected_item_id) in
      React.use_effect
        (fun () ->
          Option.iter (Menu.set_search menu) value;
          None)
        [| React.optional_dep value |];
      let on_change element =
        if Option.is_none value then Menu.set_search menu (Page.input_value element);
        on_value_change (Page.input_value element)
      in
      let ({ list; label; input } : Menu.ids) = menu.ids in
      Elements.input ~auto_focus ~placeholder ~list_id:list ~label_id:label ~active ~id:input
        ~value:(Option.value value ~default:search) ~on_change)

(* Publishes the height of [content] as a style property of [wrapper]. *)
let observe_height content wrapper =
  let frame = ref None in
  let publish () =
    let height = float_of_int (Page.offset_height content) in
    Page.set_property wrapper "--cmdk-list-height" (Text.fixed height ~digits:1 ^ "px")
  in
  let observer = Page.resize_observer (fun () -> frame := Some (Page.request_animation_frame publish)) in
  Page.observe observer content;
  fun () ->
    Option.iter Page.cancel_animation_frame !frame;
    Page.unobserve observer content

type list_props = { max_height : string; children : React.element }

let list =
  React.component (fun ({ max_height; children } : list_props) ->
      let wrapper = Page.use_node_ref () in
      let height = Page.use_node_ref () in
      let active = use_optional_state (fun { selected_item_id; _ } -> selected_item_id) in
      let menu = use_menu () in
      React.use_effect
        (fun () ->
          match (Page.node_of height, Page.node_of wrapper) with
          | Some content, Some wrapper -> Some (observe_height content wrapper)
          | _ -> None)
        [||];
      let on_ref element =
        Page.set_node height element;
        menu.list <- element
      in
      Elements.list ~ref:wrapper ~max_height ~active ~id:menu.ids.list (Elements.list_sizer ~on_ref children))

type empty_props = { class_name : string; children : React.element }

let empty =
  React.component (fun ({ class_name; children } : empty_props) ->
      let render = use_command_state (fun { filtered; _ } -> filtered.count = 0) in
      if render then Elements.empty ~class_name children else React.null)
