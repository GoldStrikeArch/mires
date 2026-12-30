(* The table's components. *)
open Vnode
open Journal

let button =
  Component.functional (fun (id, press) ->
      h "button"
        [ text "type" "button"; class_name "btn"; text "id" id; on "onClick" (fun _ -> press ()) ]
        (Text id))

type toolbar_props = { size : int; dispatch : Store.action -> unit; toggle_theme : unit -> unit }

let toolbar =
  Component.functional (fun { size; dispatch; toggle_theme } ->
      let command (id, action) = button ~key:(Name id) (id, fun () -> dispatch action) in
      let commands : (string * Store.action) array =
        [|
          ("create", Create size);
          ("append", Append size);
          ("update", Update);
          ("edit", Edit);
          ("shuffle", Shuffle);
          ("swap", Swap);
          ("insert", Insert);
          ("drop", Drop);
          ("reverse", Reverse);
          ("clear", Clear);
        |]
      in
      let commands = Array.map command commands in
      h "div" [ class_name "toolbar" ] (List [| List commands; button ("theme", toggle_theme) |]))

type row_props = { item : Store.row; selected : bool; dispatch : Store.action -> unit }

let row =
  Component.define (Component.declare ()) ~initial_state:ignore
    ~should_update:(fun (props, ()) (next, ()) ->
      next.item != props.item || next.selected <> props.selected)
    ~render:(fun _ { item = { id; label }; selected; dispatch } () ->
      let click action = on "onClick" (fun _ -> dispatch action) in
      let cell name content = h "td" [ class_name name ] content in
      let id_cell = cell "col-md-1" (Text (string_of_int id)) in
      let label_cell = cell "col-md-4" (h "a" [ click (Select id) ] (Text label)) in
      let icon = h "span" [ class_name "glyphicon glyphicon-remove"; text "aria-hidden" "true" ] Empty in
      let remove_cell = cell "col-md-1" (h "a" [ click (Remove id) ] icon) in
      h "tr"
        [ class_name (if selected then "danger" else "") ]
        (List [| id_cell; label_cell; remove_cell; cell "col-md-6" Empty |]))

(* An array with keys, text, holes and an unkeyed nested list whose element types change. *)
let stats =
  Component.functional (fun (count, selected) ->
      let digits = string_of_int (count + selected) in
      let digit i =
        let digit = digits.[i] in
        let tag = if (Char.code digit - Char.code '0') mod 2 = 0 then "u" else "s" in
        h tag [] (Text (String.make 1 digit))
      in
      let title = if selected mod 2 = 0 then Host.String "even" else Null in
      List
        [|
          h "b" [ Key (Name "count") ] (Text (string_of_int count));
          Text " rows";
          (if selected = 0 then Empty
           else
             h "i"
               [ Key (Name "selected"); Attr ("title", title) ]
               (List [| Text "row "; Text (string_of_int selected) |]));
          Empty;
          List (Array.init (String.length digits) digit);
        |])

let all_groups = [| 0; 1; 2; 3; 4; 5; 6 |]
let ghost = Component.functional (fun () -> Empty)

let trace =
  Callback
    (fun list ->
      record (if Option.is_some list then "list attached" else "list detached");
      None)

let order = Hooks.slot ()

(* Keyed fragments of zero to three nodes, sampled and reordered by a click. *)
let groups =
  Component.functional (fun () ->
      let order, set_order = Hooks.use_state order all_groups in
      let length = string_of_int (Array.length order) in
      let rule =
        Callback
          (fun _ ->
            record ("rule after " ^ length);
            Some (fun () -> record ("no rule after " ^ length)))
      in
      let mix _ = set_order (fun _ -> Store.sample all_groups 2) in
      let group id =
        let name = string_of_int id in
        fragment ~key:(Id id)
          [|
            (if id mod 4 = 1 then ghost () else h "dt" [] (Text ("term " ^ name)));
            (if id mod 3 = 0 then Empty else h "dd" [] (Text ("text " ^ name)));
            (if id mod 2 = 0 then Text ("(" ^ name ^ ")") else Empty);
          |]
      in
      h "dl" [ Ref trace ]
        (List
           [|
             h "button" [ text "type" "button"; text "id" "mix"; on "onClick" mix ] (Text "mix");
             List (Array.map group order);
             h "hr" [ Ref rule ] Empty;
           |]))
