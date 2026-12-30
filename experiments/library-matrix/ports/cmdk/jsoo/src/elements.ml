(* The host elements of cmdk and of the application. *)
open Js_of_ocaml

let any = React.any
let str text = any (Js.string text)
let flag value = any (Js.bool value)
let optional value = any (Js.Optdef.option value)
let marker name = (name, str "")
let handler f = Js.wrap_callback (fun _ -> f ())
let host name props = React.element (Js.string name) (Js.Unsafe.obj props)

(* @radix-ui/react-primitive: a component around each element, which copies its props. *)
let assign = Js.Unsafe.get (Js.Unsafe.get Js.Unsafe.global (Js.string "Object")) (Js.string "assign")

let primitive tag =
  let render props = React.element (Js.string tag) (Js.Unsafe.fun_call assign [| Js.Unsafe.obj [||]; props |]) in
  let component = Js.wrap_callback render in
  fun props -> React.element component (Js.Unsafe.obj props)

let div = primitive "div"
let input_box = primitive "input"

let hidden_style =
  Js.Unsafe.obj
    [| ("position", str "absolute");
       ("width", str "1px");
       ("height", str "1px");
       ("padding", str "0");
       ("margin", str "-1px");
       ("overflow", str "hidden");
       ("clip", str "rect(0, 0, 0, 0)");
       ("whiteSpace", str "nowrap");
       ("borderWidth", str "0") |]

let root ~class_name ~(on_key_down : Page.event -> unit) ~label ~label_id ~input_id children =
  let label =
    host "label"
      [| marker "cmdk-label";
         ("htmlFor", str input_id);
         ("id", str label_id);
         ("style", hidden_style);
         ("children", str label) |]
  in
  div
    [| ("tabIndex", any (-1));
       ("className", str class_name);
       marker "cmdk-root";
       ("onKeyDown", any (Js.wrap_callback on_key_down));
       ("children", React.array [| label; children |]) |]

let item ~(ref : Page.node_ref) ~id ~disabled ~selected ~on_pointer_move ~on_click children =
  div
    [| ("ref", any ref);
       ("id", str id);
       marker "cmdk-item";
       ("role", str "option");
       ("aria-disabled", flag disabled);
       ("aria-selected", flag selected);
       ("data-disabled", flag disabled);
       ("data-selected", flag selected);
       ("onPointerMove", optional (Option.map handler on_pointer_move));
       ("onClick", optional (Option.map handler on_click));
       ("children", children) |]

let group_heading ~(ref : Page.node_ref) ~id heading =
  host "div"
    [| ("ref", any ref);
       marker "cmdk-group-heading";
       ("aria-hidden", flag true);
       ("id", str id);
       ("children", heading) |]

let group_items ~labelled_by children =
  host "div"
    [| marker "cmdk-group-items";
       ("role", str "group");
       ("aria-labelledby", optional (Option.map Js.string labelled_by));
       ("children", children) |]

let group ~(ref : Page.node_ref) ~class_name ~hidden ~heading items =
  div
    [| ("ref", any ref);
       ("className", str class_name);
       marker "cmdk-group";
       ("role", str "presentation");
       ("hidden", optional (if hidden then Some Js._true else None));
       ("children", React.array [| Option.value heading ~default:React.null; items |]) |]

let separator () = div [| marker "cmdk-separator"; ("role", str "separator") |]

class type change_event = object
  method target : Page.element Js.readonly_prop
end

let input ~auto_focus ~placeholder ~list_id ~label_id ~active ~id ~(value : Text.t) ~on_change =
  let on_change (event : change_event Js.t) = on_change event##.target in
  input_box
    [| ("autoFocus", flag auto_focus);
       ("placeholder", str placeholder);
       marker "cmdk-input";
       ("autoComplete", str "off");
       ("autoCorrect", str "off");
       ("spellCheck", flag false);
       ("aria-autocomplete", str "list");
       ("role", str "combobox");
       ("aria-expanded", flag true);
       ("aria-controls", str list_id);
       ("aria-labelledby", str label_id);
       ("aria-activedescendant", optional (Option.map Js.string active));
       ("id", str id);
       ("type", str "text");
       ("value", any value);
       ("onChange", any (Js.wrap_callback on_change)) |]

(* A new ref function in every render, as in the original, so that React sets it again. *)
let list_sizer ~on_ref children =
  let on_ref (element : Page.element Js.opt) = on_ref (Js.Opt.to_option element) in
  host "div" [| ("ref", any (Js.wrap_callback on_ref)); marker "cmdk-list-sizer"; ("children", children) |]

let list ~(ref : Page.node_ref) ~max_height ~active ~id children =
  div
    [| ("ref", any ref);
       ("style", Js.Unsafe.obj [| ("maxHeight", str max_height); ("overflow", str "auto") |]);
       marker "cmdk-list";
       ("role", str "listbox");
       ("tabIndex", any (-1));
       ("aria-activedescendant", optional (Option.map Js.string active));
       ("aria-label", str "Suggestions");
       ("id", str id);
       ("children", children) |]

let empty ~class_name children =
  div
    [| ("className", str class_name); marker "cmdk-empty"; ("role", str "presentation"); ("children", children) |]

(* The application's own elements *)

let content name text = host name [| ("children", text) |]

let command_label ~name ~shortcut =
  React.fragments [| content "span" (React.text name); content "kbd" (str shortcut) |]

let footer text = content "footer" (React.text text)
let strong text = content "strong" (React.text text)
