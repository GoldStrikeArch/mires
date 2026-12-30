(* The hooks and the root component of cmdk around the menu of menu.ml. *)
let use_lazy_ref init =
  let ref = React.use_ref None in
  match React.current ref with
  | Some value -> value
  | None ->
    let value = init () in
    React.set_current ref (Some value);
    value

(* Keeps the value of the latest committed render. *)
let use_as_ref value =
  let latest = React.use_ref value in
  React.use_layout_effect_always (fun () ->
      React.set_current latest value;
      None);
  latest

(* @radix-ui/react-id *)
let use_radix_id () = "radix-" ^ React.use_id ()

let menu_context : Menu.t React.context = React.create_context ()

let use_menu () =
  match React.use_context menu_context with
  | Some menu -> menu
  | None -> invalid_arg "a part of a command menu needs a root"

(* Run a selector against the state of the menu. React compares the results, so a value that can be
   absent has its own hook. *)
let use_command_state select =
  let menu = use_menu () in
  Listeners.use_snapshot menu.listeners (fun () -> select menu.state)

let use_optional_state select =
  let menu = use_menu () in
  Listeners.use_optional_snapshot menu.listeners (fun () -> select menu.state)

(* Tells the menu the value of an item or a group: [text], else the rendered text of [source]. *)
let use_value id element text source aliases =
  let current = React.use_ref None in
  let menu = use_menu () in
  React.use_layout_effect_always (fun () ->
      let value =
        match (text, Page.node_of source) with
        | Some text, _ -> Some (Text.trim text)
        | None, Some source -> Some (Text.trim (Page.text_content source))
        | None, None -> React.current current
      in
      Menu.set_text menu id value (Array.map Text.trim aliases);
      (* A group without a heading has no value, which upstream writes as "undefined". *)
      let attribute = Option.value value ~default:Text.undefined in
      Option.iter (fun element -> Page.set_attribute element Menu.value_attribute attribute) (Page.node_of element);
      React.set_current current value;
      None);
  current

type props = { label : string; class_name : string; options : Menu.options; children : React.element }

let root =
  React.component (fun { label; class_name; options; children } ->
      let list = use_radix_id () in
      let label_id = use_radix_id () in
      let input = use_radix_id () in
      let scheduled, reschedule = React.use_state (fun () -> ref ()) in
      let menu =
        use_lazy_ref (fun () ->
            Menu.make options { list; label = label_id; input } (fun () -> reschedule (fun _ -> ref ())))
      in
      React.use_layout_effect_always (fun () ->
          menu.options <- options;
          None);
      React.use_layout_effect
        (fun () ->
          Menu.run_tasks menu;
          None)
        [| React.dep scheduled |];
      React.use_layout_effect
        (fun () ->
          Option.iter
            (fun value ->
              menu.state.value <- Some (Text.trim value);
              Menu.emit menu)
            options.value;
          None)
        [| React.optional_dep options.value |];
      React.use_layout_effect
        (fun () ->
          Menu.schedule menu Scroll_on_mount (fun () -> Menu.scroll_to_selected menu);
          None)
        [||];
      Elements.root ~class_name ~on_key_down:(Menu.on_key_down menu) ~label ~label_id ~input_id:input
        (React.provide menu_context menu children))
