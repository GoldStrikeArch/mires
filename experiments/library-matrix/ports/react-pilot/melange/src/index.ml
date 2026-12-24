(* The React pilot (libraries/react-pilot/reference.mjs) in Melange. *)
open React

type item = { id : int; active : bool; select : int -> unit }
type app = { count : int }

let effects = ref 0

let item =
  memo (fun { id; active; select } ->
      tags "li"
        [%mel.obj
          { className = (if active then "active" else "");
            onClick = (fun () -> select id);
            children = [| text "item "; int id |] }])

let app { count } =
  let clicks, set_clicks = use_state (fun () -> 0) in
  let selected, set_selected = use_state (fun () -> -1) in
  let select = use_callback (fun id -> set_selected (fun _ -> id)) [||] in
  let button = use_ref Js.Nullable.null in
  use_effect
    (fun () ->
      incr effects;
      Js.Nullable.iter ~f:(fun [@u] node -> Dom.set_title node ("clicked " ^ string_of_int clicks)) button.current)
    [| clicks |];
  let items = Array.init (count + clicks) (fun id -> jsx_keyed item { id; active = id = selected; select } id) in
  tags "div"
    [%mel.obj
      { children =
          [| tag "button"
               [%mel.obj { ref = button; onClick = (fun () -> set_clicks (fun n -> n + 1)); children = int clicks }];
             tag "ul" [%mel.obj { style = [%mel.obj { height = string_of_int count ^ "px" }]; children = array items }]
          |] }]

type input = { count : int; clicks : int }
type row

external row : 'a -> row = "%identity"

let run (input : input) =
  effects := 0;
  let host = Dom.create "div" in
  Dom.append Dom.body host;
  let root = Dom.create_root host in
  (* Fun.protect needs a backtrace primitive Melange does not provide. *)
  let finish () =
    Dom.flush_sync (fun () -> Dom.unmount root);
    Dom.remove host
  in
  try
    Dom.flush_sync (fun () -> Dom.render root (jsx (component app) { count = input.count }));
    let out = [| row (Dom.inner_html host) |] in
    let push value = ignore (Js.Array.push ~value out) in
    for i = 0 to input.clicks - 1 do
      Dom.flush_sync (fun () -> Dom.click (Dom.query host "button"));
      let items = Dom.query_all host "li" in
      let count = Array.length items in
      Dom.flush_sync (fun () -> Dom.click (Array.unsafe_get items (i * 7 mod count)));
      push (row (count, Dom.text_content (Dom.query host ".active")))
    done;
    push (row (Dom.inner_html host));
    push (row !effects);
    finish ();
    out
  with error ->
    finish ();
    raise error
