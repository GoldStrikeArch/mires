(* The application of program.mjs: a command palette over a catalogue in state. *)

(* What the rows report: renders of item contents, selections and value changes. *)
type log = { mutable rendered : int; mutable selects : int; mutable changes : int; mutable hash : int }

type setup = {
  catalog : Catalog.t;
  log : log;
  filter : Menu.filter option;
  filtering : bool;
  loop : bool;
  vim : bool;
  keyboard_only : bool;
  pinned : bool;
  controlled : bool;
  controlled_search : bool;
}

type 'a update = ('a -> 'a) -> unit

(* The state of the latest render, for the user that the program plays. *)
type app = { catalog : Catalog.t; set_catalog : Catalog.t update; set_filtering : bool update }

(* A filter an application might pass instead of command-score: every typed word must occur. *)
let word_filter value search keywords =
  let words = List.filter (fun word -> not (Text.is_empty word)) (Text.split Text.space (Text.lower search)) in
  let matches text = List.for_all (fun word -> Text.includes (Text.lower text) word) words in
  if matches value then 1. else if Array.exists matches keywords then 0.5 else 0.

type label_props = { command : Catalog.command; log : log }

let command_label =
  React.component (fun { command = { name; shortcut; _ }; log } ->
      log.rendered <- log.rendered + 1;
      Elements.command_label ~name ~shortcut)

let no_results =
  React.component (fun () ->
      let search = Command.use_command_state (fun { search; _ } -> search) in
      React.text (Text.concat [ Words.no_match_before; search; Words.no_match_after ]))

let count =
  React.component (fun () ->
      let count = Command.use_command_state (fun { filtered; _ } -> filtered.count) in
      Elements.footer (Text.of_string (string_of_int count ^ " commands")))

let item on_select log ({ id; name; kind; keywords; disabled; _ } as command : Catalog.command) =
  let content () = React.jsx command_label { command; log } in
  let props : Parts.item_props =
    match kind with
    | Text_child -> { value = None; keywords = [||]; disabled; on_select; children = React.text name }
    | Explicit_value ->
      { value = Some (Text.concat [ name; Text.space ]); keywords; disabled; on_select; children = content () }
    | Element_child -> { value = None; keywords; disabled; on_select; children = content () }
  in
  React.jsx_keyed Parts.item props id

let heading ({ title; style; _ } : Catalog.group) =
  match style with
  | Missing -> None
  | Title -> Some (React.text title)
  | Element -> Some (Elements.strong title)

let group on_select log ({ id; pinned; commands; _ } as group : Catalog.group) =
  let children = React.array (Array.map (item on_select log) commands) in
  React.jsx_keyed Parts.group { heading = heading group; force_mount = pinned; class_name = "group"; children } id

let list_children ({ loose; groups } : Catalog.t) ~pinned ~on_select ~log =
  let no_match : Parts.empty_props = { class_name = "empty"; children = React.plain no_results } in
  React.array
    (Array.concat
       [ [| React.jsx_keyed Parts.empty no_match "empty" |];
         Array.map (item on_select log) loose;
         [| React.jsx_keyed Parts.separator { always_render = pinned } "separator" |];
         Array.map (group on_select log) groups ])

type props = { setup : setup; app : app option ref }

let component =
  React.component (fun { setup; app } ->
      let ({ log; pinned; _ } : setup) = setup in
      let catalog, set_catalog = React.use_state (fun () -> setup.catalog) in
      let filtering, set_filtering = React.use_state (fun () -> setup.filtering) in
      let value, set_value = React.use_state (fun () -> Text.empty) in
      let search, set_search = React.use_state (fun () -> Text.empty) in
      app := Some { catalog; set_catalog; set_filtering };
      let on_value_change =
        React.use_callback
          (fun next ->
            log.changes <- log.changes + 1;
            set_value (fun _ -> next))
          [| React.dep log |]
      in
      let on_search_change = React.use_callback (fun next -> set_search (fun _ -> next)) [||] in
      let on_select =
        React.use_callback
          (fun selected ->
            log.selects <- log.selects + 1;
            log.hash <- Random.hash_string log.hash selected)
          [| React.dep log |]
      in
      let list =
        React.use_memo
          (fun () -> list_children catalog ~pinned ~on_select ~log)
          [| React.dep catalog; React.dep setup; React.dep on_select; React.dep log |]
      in
      let options : Menu.options =
        { value = (if setup.controlled then Some value else None);
          on_value_change;
          filter = setup.filter;
          should_filter = filtering;
          loop = setup.loop;
          disable_pointer_selection = setup.keyboard_only;
          vim_bindings = setup.vim }
      in
      let input : Parts.input_props =
        { value = (if setup.controlled_search then Some search else None);
          on_value_change = on_search_change;
          placeholder = "Type a command";
          auto_focus = true }
      in
      let children =
        React.array
          [| React.jsx_keyed Parts.input input "input";
             React.jsx_keyed Parts.list { max_height = "400px"; children = list } "list";
             React.plain_keyed count "count" |]
      in
      React.jsx Command.root { label = "Command palette"; class_name = "palette"; options; children })

(* An update that takes the ones waiting from passive effects along. *)
type pulse_props = { pulse : int update ref }

let pulse =
  React.component (fun { pulse } ->
      let _, set_count = React.use_state (fun () -> 0) in
      pulse := set_count;
      React.null)
