(* The host elements of cmdk and of the application. A record type stands for the props of one kind of
   element, in the order in which React writes the attributes. *)
external copy : (_[@mel.as {json|{}|json}]) -> 'props -> 'props = "assign" [@@mel.scope "Object"]
external host : string -> 'props -> React.element = "jsx" [@@mel.module "react/jsx-runtime"]

(* @radix-ui/react-primitive: a component around each element, which copies its props. *)
let div props = host "div" (copy props)
let input_box props = host "input" (copy props)
let primitive props = React.jsx (React.component div) props

type hidden_style = {
  position : string;
  width : string;
  height : string;
  padding : string;
  margin : string;
  overflow : string;
  clip : string;
  white_space : string; [@mel.as "whiteSpace"]
  border_width : string; [@mel.as "borderWidth"]
}

let hidden_style =
  { position = "absolute";
    width = "1px";
    height = "1px";
    padding = "0";
    margin = "-1px";
    overflow = "hidden";
    clip = "rect(0, 0, 0, 0)";
    white_space = "nowrap";
    border_width = "0" }

type label_props = {
  mark : string; [@mel.as "cmdk-label"]
  html_for : string; [@mel.as "htmlFor"]
  id : string;
  style : hidden_style;
  children : string;
}

type root_props = {
  tab_index : int; [@mel.as "tabIndex"]
  class_name : string; [@mel.as "className"]
  mark : string; [@mel.as "cmdk-root"]
  on_key_down : Page.event -> unit; [@mel.as "onKeyDown"]
  children : React.element array;
}

let root ~class_name ~on_key_down ~label ~label_id ~input_id children =
  let label =
    host "label" { mark = ""; html_for = input_id; id = label_id; style = hidden_style; children = label }
  in
  primitive { tab_index = -1; class_name; mark = ""; on_key_down; children = [| label; children |] }

type item_props = {
  ref : Page.node_ref;
  id : string;
  mark : string; [@mel.as "cmdk-item"]
  role : string;
  aria_disabled : bool; [@mel.as "aria-disabled"]
  aria_selected : bool; [@mel.as "aria-selected"]
  data_disabled : bool; [@mel.as "data-disabled"]
  data_selected : bool; [@mel.as "data-selected"]
  on_pointer_move : (unit -> unit) option; [@mel.as "onPointerMove"]
  on_click : (unit -> unit) option; [@mel.as "onClick"]
  children : React.element;
}

let item ~ref ~id ~disabled ~selected ~on_pointer_move ~on_click children =
  primitive
    { ref;
      id;
      mark = "";
      role = "option";
      aria_disabled = disabled;
      aria_selected = selected;
      data_disabled = disabled;
      data_selected = selected;
      on_pointer_move;
      on_click;
      children }

type heading_props = {
  ref : Page.node_ref;
  mark : string; [@mel.as "cmdk-group-heading"]
  aria_hidden : bool; [@mel.as "aria-hidden"]
  id : string;
  children : React.element;
}

let group_heading ~ref ~id heading = host "div" { ref; mark = ""; aria_hidden = true; id; children = heading }

type group_items_props = {
  mark : string; [@mel.as "cmdk-group-items"]
  role : string;
  labelled_by : string option; [@mel.as "aria-labelledby"]
  children : React.element;
}

let group_items ~labelled_by children = host "div" { mark = ""; role = "group"; labelled_by; children }

type group_props = {
  ref : Page.node_ref;
  class_name : string; [@mel.as "className"]
  mark : string; [@mel.as "cmdk-group"]
  role : string;
  hidden : bool option;
  children : React.element option * React.element;
}

let group ~ref ~class_name ~hidden ~heading items =
  let hidden = if hidden then Some true else None in
  primitive { ref; class_name; mark = ""; role = "presentation"; hidden; children = (heading, items) }

type separator_props = { mark : string; [@mel.as "cmdk-separator"] role : string }

let separator () = primitive { mark = ""; role = "separator" }

type input_props = {
  auto_focus : bool; [@mel.as "autoFocus"]
  placeholder : string;
  mark : string; [@mel.as "cmdk-input"]
  auto_complete : string; [@mel.as "autoComplete"]
  auto_correct : string; [@mel.as "autoCorrect"]
  spell_check : bool; [@mel.as "spellCheck"]
  autocomplete : string; [@mel.as "aria-autocomplete"]
  role : string;
  expanded : bool; [@mel.as "aria-expanded"]
  controls : string; [@mel.as "aria-controls"]
  labelled_by : string; [@mel.as "aria-labelledby"]
  active : string option; [@mel.as "aria-activedescendant"]
  id : string;
  type_ : string; [@mel.as "type"]
  value : string;
  on_change : Page.event -> unit; [@mel.as "onChange"]
}

let input ~auto_focus ~placeholder ~list_id ~label_id ~active ~id ~value ~on_change =
  React.jsx (React.component input_box)
    { auto_focus;
      placeholder;
      mark = "";
      auto_complete = "off";
      auto_correct = "off";
      spell_check = false;
      autocomplete = "list";
      role = "combobox";
      expanded = true;
      controls = list_id;
      labelled_by = label_id;
      active;
      id;
      type_ = "text";
      value;
      on_change = (fun event -> on_change (Page.target event)) }

type sizer_props = {
  ref : Page.element Js.null -> unit;
  mark : string; [@mel.as "cmdk-list-sizer"]
  children : React.element;
}

(* A new ref function in every render, as in the original, so that React sets it again. *)
let list_sizer ~on_ref children =
  host "div" { ref = (fun element -> on_ref (Js.Null.toOption element)); mark = ""; children }

type list_style = { max_height : string; [@mel.as "maxHeight"] overflow : string }

type list_props = {
  ref : Page.node_ref;
  style : list_style;
  mark : string; [@mel.as "cmdk-list"]
  role : string;
  tab_index : int; [@mel.as "tabIndex"]
  active : string option; [@mel.as "aria-activedescendant"]
  label : string; [@mel.as "aria-label"]
  id : string;
  children : React.element;
}

let list ~ref ~max_height ~active ~id children =
  let style = { max_height; overflow = "auto" } in
  primitive { ref; style; mark = ""; role = "listbox"; tab_index = -1; active; label = "Suggestions"; id; children }

type empty_props = {
  class_name : string; [@mel.as "className"]
  mark : string; [@mel.as "cmdk-empty"]
  role : string;
  children : React.element;
}

let empty ~class_name children = primitive { class_name; mark = ""; role = "presentation"; children }

(* The application's own elements *)

type 'children content = { children : 'children }

let command_label ~name ~shortcut =
  React.fragments [| host "span" { children = name }; host "kbd" { children = shortcut } |]

let footer text = host "footer" { children = text }
let strong text = host "strong" { children = text }
