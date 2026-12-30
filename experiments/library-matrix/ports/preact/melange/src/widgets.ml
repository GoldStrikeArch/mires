(* The stateful tree, the form and the error boundaries. *)
open Vnode
open Journal

let theme = Context.make "light"

type branch_props = { path : string; depth : int; breadth : int }

let open_slot = Hooks.slot ()
let count_slot = Hooks.slot ()
let button_slot = Hooks.slot ()
let label_slot = Hooks.slot ()
let bump_slot = Hooks.slot ()

let branch =
  Component.recursive (fun branch { path; depth; breadth } ->
      let theme = Hooks.use_context theme in
      let is_open, set_open = Hooks.use_state open_slot (depth > 1) in
      let count, add = Hooks.use_reducer count_slot ( + ) 0 in
      let button = Hooks.use_ref button_slot None in
      let label =
        Hooks.use_memo label_slot [ String path; Int count ] (fun () -> path ^ "/" ^ string_of_int count)
      in
      let bump =
        Hooks.use_memo bump_slot [ Int depth ] (fun () _ ->
            add 1;
            add depth)
      in
      Hooks.use_layout_effect [ String path; Bool is_open ] (fun () ->
          record ((if is_open then "open " else "shut ") ^ path);
          Some (fun () -> record ("toggle " ^ path)));
      Hooks.use_effect [ String label ] (fun () ->
          Option.iter (fun button -> Host.set_title button label) !button;
          record ("count " ^ label);
          Some (fun () -> record ("leave " ^ label)));
      let child i = branch ~key:(Id i) { path = path ^ "." ^ string_of_int i; depth = depth - 1; breadth } in
      let children = if is_open && depth > 0 then Array.init breadth child else [||] in
      let style =
        [
          ("paddingLeft", Some (string_of_int (depth * 8) ^ "px"));
          ("--level", Some (string_of_int depth));
          ("color", if is_open then Some "green" else None);
        ]
      in
      let toggle =
        [
          class_name "toggle";
          Attr ("aria-expanded", Bool is_open);
          on "onClick" (fun _ -> set_open (fun is_open -> not is_open));
        ]
      in
      h "li"
        [ class_name theme; Attr ("style", Style style) ]
        (List
           [|
             h "button"
               [ text "type" "button"; class_name "bump"; Ref (Object button); on "onClick" bump ]
               (Text label);
             h "a" toggle (Text (if is_open then "-" else "+"));
             (if Array.length children > 0 then h "ul" [] (List children) else Empty);
           |]))

type form_state = { text : string; checked : bool; edits : int }

let form_class = Component.declare ()

let form =
  let update = Component.update in
  Component.define form_class
    ~initial_state:(fun _ -> { text = ""; checked = false; edits = 0 })
    ~did_mount:(fun _ -> record "form mounted")
    ~did_update:(fun (old_hint, old) (hint, state) ->
      let edits { edits; _ } = string_of_int edits in
      record (String.concat " " [ "form"; old_hint; edits old; ">"; hint; edits state ]))
    ~will_unmount:(fun _ -> record "form unmounted")
    ~render:(fun this hint { text = content; checked; edits } ->
      let input event =
        update this form_class (fun state -> { state with text = Host.target_value event ^ "!" });
        update this form_class (fun state -> { state with edits = state.edits + 1 })
      in
      let check _ =
        update this form_class
          (fun state -> { state with checked = not state.checked })
          ~callback:(fun () -> record "checked")
      in
      let force _ = Component.force_update this ~callback:(fun () -> record "forced") in
      let style =
        if checked then Host.String "color: red"
        else Style [ ("color", Some "blue"); ("fontWeight", Some "bold") ]
      in
      fragment
        [|
          h "input"
            [
              text "id" "text";
              text "type" "text";
              text "placeholder" hint;
              text "value" content;
              on "onInput" input;
            ]
            Empty;
          h "input"
            [
              text "id" "check"; text "type" "checkbox"; Attr ("checked", Bool checked); on "onChange" check;
            ]
            Empty;
          h "label"
            [
              text "id" "force";
              Attr ("tabIndex", Int edits);
              Attr ("style", style);
              Attr ("onClick", if checked then Null else Handler force);
            ]
            (Text content);
          (if checked then
             h "svg" [ class_name "mark"; text "viewBox" "0 0 8 8" ] (h "path" [ text "d" "M1 4l2 2 4-4" ] Empty)
           else Empty);
        |])

exception Blown of string

let message = function Blown message -> message | _ -> "unexpected"
let boundary_class = Component.declare ()

let boundary =
  Component.define boundary_class ~initial_state:(fun _ -> None)
    ~state_from_error:(fun _ error -> Some (message error))
    ~did_catch:(fun _ error -> record ("caught " ^ message error))
    ~render:(fun this content error ->
      match error with
      | None -> content
      | Some error ->
          let retry _ = Component.update this boundary_class (fun _ -> None) in
          h "p"
            [ text "role" "alert" ]
            (List
               [|
                 Text error;
                 h "button" [ text "type" "button"; class_name "retry"; on "onClick" retry ] (Text "retry");
               |]))

type fuse = Render | Layout | Effect

let fuse_name = function Render -> "render" | Layout -> "layout" | Effect -> "effect"
let heat_slot = Hooks.slot ()

let fuse =
  Component.functional (fun kind ->
      let heat, set_heat = Hooks.use_state heat_slot 0 in
      let blow at = if at = kind && heat = 2 then raise (Blown (fuse_name kind ^ " fuse")) in
      blow Render;
      Hooks.use_layout_effect [ Int heat ] (fun () ->
          blow Layout;
          None);
      Hooks.use_effect [ Int heat ] (fun () ->
          blow Effect;
          None);
      h "button"
        [ text "type" "button"; class_name "fuse"; on "onClick" (fun _ -> set_heat succ) ]
        (Text (fuse_name kind ^ " " ^ string_of_int heat)))
