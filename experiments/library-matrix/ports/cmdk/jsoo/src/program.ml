(* The user of program.mjs, who types, presses keys, clicks and edits the commands through DOM events. *)
open Palette

type input = {
  seed : int;
  salt : int;
  commands : int;
  groups : int;
  distinct : int;
  disabled : int;
  blank : bool;
  pinned : bool;
  filter : string;
  filtering : bool;
  loop : bool;
  vim : bool;
  keyboard_only : bool;
  controlled : bool;
  controlled_search : bool;
  recall : int;
  length : int;
  steps : int;
  script : string array;
  stride : int;
  detail : bool;
}

type row = {
  op : string;
  typed : Text.t;
  items : int;
  footer : Text.t;
  selected : Text.t option;
  is_active : bool;
  is_empty : bool;
  scroll_top : float;
  rendered : int;
  selects : int;
  changes : int;
  hash : int;
}

type output = Row of row | Html of Text.t

let host_style = "position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif"

(* React's ids count up for the lifetime of the page: number them by first appearance. *)
let normalise_ids html =
  let seen = Table.create 16 in
  let number part =
    let stop = Text.index_from part Text.underscore 0 in
    let id = Text.to_string (Text.slice part 0 stop) in
    if not (Table.mem seen id) then Table.replace seen id (Table.length seen);
    let n = Option.value (Table.find_opt seen id) ~default:0 in
    Text.concat [ Text.of_string ("#" ^ string_of_int n); Text.slice part (stop + 1) (Text.length part) ]
  in
  match Text.split (Text.of_string "radix-_r_") html with
  | head :: parts -> Text.concat (head :: List.map number parts)
  | [] -> html

let required = function Some element -> element | None -> failwith "the palette renders this element"

let rec take count = function
  | character :: rest when count > 0 -> character :: take (count - 1) rest
  | _ -> []

let run input =
  let below random n = int_of_float (random () *. float_of_int n) in
  let int = below (Random.mulberry32 input.seed) in
  let pick = below (Random.mulberry32 (input.seed + input.salt)) in
  let choose values = values.(int (Array.length values)) in
  let generator =
    Catalog.generator ~pick ~distinct:input.distinct ~disabled:input.disabled ~blank:input.blank ~pinned:input.pinned
  in
  let log = { rendered = 0; selects = 0; changes = 0; hash = 0 } in
  let setup =
    { catalog = Catalog.make generator ~commands:input.commands ~groups:input.groups;
      log;
      filter = (if input.filter = "words" then Some word_filter else None);
      filtering = input.filtering;
      loop = input.loop;
      vim = input.vim;
      keyboard_only = input.keyboard_only;
      pinned = input.pinned;
      controlled = input.controlled;
      controlled_search = input.controlled_search }
  in
  let filtering = ref input.filtering in
  (* The characters the user is still going to type. *)
  let target = ref [] in

  let app = ref None in
  let pulse = ref (fun _ -> ()) in
  let host = Page.create_element "div" in
  Page.set_css_text host host_style;
  Page.append_child (Page.body ()) host;
  let root = React.create_root host in
  let act action =
    React.flush_sync action;
    for _ = 1 to 2 do
      React.flush_sync (fun () -> !pulse (fun n -> n + 1))
    done
  in
  let current () = match !app with Some app -> app | None -> failwith "the palette has rendered" in

  let session () =
    act (fun () ->
        React.render root
          (React.fragments [| React.jsx component { setup; app }; React.jsx Palette.pulse { pulse } |]));
    let box = required (Page.query host "[cmdk-input]") in
    let list = required (Page.query host "[cmdk-list]") in
    let items () = Page.query_all list "[cmdk-item]" in
    let value_text element = Option.value (Menu.value_of element) ~default:Text.empty in

    let out = ref [] in
    let look op =
      let items = items () in
      Array.iteri
        (fun n item ->
          if n mod input.stride = 0 then log.hash <- Random.hash_string (Random.mix log.hash n) (value_text item))
        items;
      Array.iter
        (fun group ->
          let hash = Random.hash_string log.hash (value_text group) in
          log.hash <- Random.mix hash (if Page.hidden group then 1 else 0))
        (Page.query_all list "[cmdk-group]");
      let selected = Page.query list {|[cmdk-item][aria-selected="true"]|} in
      let active = Option.map Text.to_string (Page.attribute box "aria-activedescendant") in
      let is_active = Option.is_some active && Option.equal String.equal active (Option.map Page.id selected) in
      let row =
        { op;
          typed = Page.input_value box;
          items = Array.length items;
          footer = Page.text_content (required (Page.query host "footer"));
          selected = Option.bind selected Menu.value_of;
          is_active;
          is_empty = Option.is_some (Page.query list "[cmdk-empty]");
          scroll_top = Float.floor (Page.scroll_top list +. 0.5);
          rendered = log.rendered;
          selects = log.selects;
          changes = log.changes;
          hash = log.hash }
      in
      out := Row row :: !out;
      if input.detail then out := Html (normalise_ids (Page.inner_html host)) :: !out
    in

    let typed_length () = Text.length (Page.input_value box) in
    (* Replaces the end of the text, as typing, pasting and deleting do, and tells the page. *)
    let edit start text =
      act (fun () ->
          Page.set_range_text box text start (typed_length ());
          Page.send_input box)
    in
    let append text = edit (typed_length ()) text in
    let press ?modifier key = act (fun () -> Page.send_key box key modifier) in
    (* Some of the characters of a command's name, in order: what a user remembers of it. *)
    let choose_target () =
      let commands = Catalog.commands (current ()).catalog in
      if Array.length commands = 0 then [ Text.of_string "?" ]
      else
        let { name; _ } : Catalog.command = commands.(pick (Array.length commands)) in
        let text = if pick 4 = 0 then name else Text.lower name in
        match List.filter (fun _ -> pick 100 < input.recall) (Text.characters text) with
        | [] -> [ Text.of_string "e" ]
        | characters -> take input.length characters
    in
    let point send =
      let items = items () in
      let count = Array.length items in
      if count > 0 then
        let item = items.(int (min count 40)) in
        act (fun () -> send item)
    in
    let change update = act (fun () -> (current ()).set_catalog update) in
    let with_random_command use =
      let commands = Catalog.commands (current ()).catalog in
      if Array.length commands > 0 then use (choose commands)
    in
    let random_place () = int (Array.length (current ()).catalog.groups + 1) in

    let step = function
      | "type" -> (
        if !target = [] then target := choose_target ();
        match !target with
        | character :: rest ->
          target := rest;
          append character
        | [] -> ())
      | "typo" ->
        let index = pick (Text.length Words.typos) in
        append (Text.char_at Words.typos index)
      | "back" ->
        let text = Page.input_value box in
        let last = List.fold_left (fun _ character -> character) Text.empty (Text.characters text) in
        edit (Text.length text - Text.length last) Text.empty
      | "clear" ->
        target := [];
        edit 0 Text.empty
      | "paste" ->
        let text = Text.concat (choose_target ()) in
        target := [];
        edit 0 text
      | "down" -> press "ArrowDown"
      | "up" -> press "ArrowUp"
      | "ctrl-n" -> press "n" ~modifier:Page.Ctrl
      | "ctrl-p" -> press "p" ~modifier:Page.Ctrl
      | "ctrl-j" -> press "j" ~modifier:Page.Ctrl
      | "ctrl-k" -> press "k" ~modifier:Page.Ctrl
      | "alt-down" -> press "ArrowDown" ~modifier:Page.Alt
      | "alt-up" -> press "ArrowUp" ~modifier:Page.Alt
      | "meta-down" -> press "ArrowDown" ~modifier:Page.Meta
      | "meta-up" -> press "ArrowUp" ~modifier:Page.Meta
      | "home" -> press "Home"
      | "end" -> press "End"
      | "enter" -> press "Enter"
      | "compose" -> press "Enter" ~modifier:Page.Composing
      | "letter" -> press "n"
      | "hover" -> point Page.send_pointer_move
      | "click" -> point Page.send_click
      | "add" ->
        let command = Catalog.new_command generator in
        let place = random_place () in
        change (fun catalog -> Catalog.with_command catalog place command)
      | "remove" -> with_random_command (fun { id; _ } -> change (fun catalog -> Catalog.without_command catalog id))
      | "regroup" ->
        with_random_command (fun command ->
            let place = random_place () in
            change (fun catalog -> Catalog.with_command (Catalog.without_command catalog command.id) place command))
      | "rename" ->
        with_random_command (fun command ->
            let command = { command with name = Catalog.new_name generator } in
            change (fun catalog -> Catalog.replace_command catalog command))
      | "disable" ->
        with_random_command (fun command ->
            let command = { command with disabled = not command.disabled } in
            change (fun catalog -> Catalog.replace_command catalog command))
      | "add-group" ->
        let group = Catalog.new_group generator 2 in
        change (fun catalog -> Catalog.with_group catalog group)
      | "drop-group" ->
        let { groups; _ } : Catalog.t = (current ()).catalog in
        if Array.length groups > 0 then
          let { id; _ } : Catalog.group = choose groups in
          change (fun catalog -> Catalog.without_group catalog id)
      | "filtering" ->
        filtering := not !filtering;
        let next = !filtering in
        act (fun () -> (current ()).set_filtering (fun _ -> next))
      | op -> invalid_arg ("unknown operation " ^ op)
    in

    look "mount";
    for n = 0 to input.steps - 1 do
      let op = input.script.(n mod Array.length input.script) in
      step op;
      look op
    done;
    Array.of_list (List.rev !out)
  in
  let leave () =
    React.flush_sync (fun () -> React.unmount root);
    Page.remove host
  in
  (* Melange lacks a primitive that [Fun.protect] needs. *)
  match session () with
  | output ->
    leave ();
    output
  | exception error ->
    leave ();
    raise error
