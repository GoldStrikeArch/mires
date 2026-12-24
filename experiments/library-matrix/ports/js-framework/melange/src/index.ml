(* The keyed `react-hooks` entry of js-framework-benchmark in Melange: the four components and the
   driver of libraries/js-framework/reference.mjs. *)
open React
open Store

type row_props = { selected : bool; item : row; dispatch : action dispatch }
type button_props = { id : string; title : string; cb : unit -> unit }
type jumbotron_props = { dispatch : action dispatch }
type icon_props = { className : string; aria_hidden : string [@mel.as "aria-hidden"] }

let icon className = tag "span" { className; aria_hidden = "true" }

let row =
  memo
    (fun { selected; item; dispatch } ->
      tags "tr"
        [%mel.obj
          { className = (if selected then "danger" else "");
            children =
              [| tag "td" [%mel.obj { className = "col-md-1"; children = int item.id }];
                 tag "td"
                   [%mel.obj
                     { className = "col-md-4";
                       children =
                         tag "a"
                           [%mel.obj
                             { onClick = (fun () -> (dispatch (Select item.id) [@u])); children = text item.label }] }];
                 tag "td"
                   [%mel.obj
                     { className = "col-md-1";
                       children =
                         tag "a"
                           [%mel.obj
                             { onClick = (fun () -> (dispatch (Remove item.id) [@u]));
                               children = icon "glyphicon glyphicon-remove" }] }];
                 tag "td" [%mel.obj { className = "col-md-6" }] |] }])
    (fun [@u] (prev : row_props) (next : row_props) -> prev.selected = next.selected && prev.item == next.item)

let button { id; title; cb } =
  tag "div"
    [%mel.obj
      { className = "col-sm-6 smallpad";
        children =
          tag "button"
            [%mel.obj
              { _type = "button"; className = "btn btn-primary btn-block"; id; onClick = cb; children = text title }] }]

let jumbotron =
  memo
    (fun { dispatch } ->
      let button id title action = jsx (component button) { id; title; cb = (fun () -> (dispatch action [@u])) } in
      tag "div"
        [%mel.obj
          { className = "jumbotron";
            children =
              tags "div"
                [%mel.obj
                  { className = "row";
                    children =
                      [| tag "div"
                           [%mel.obj
                             { className = "col-md-6";
                               children = tag "h1" [%mel.obj { children = text "React Hooks keyed" }] }];
                         tag "div"
                           [%mel.obj
                             { className = "col-md-6";
                               children =
                                 tags "div"
                                   [%mel.obj
                                     { className = "row";
                                       children =
                                         [| button "run" "Create 1,000 rows" Run;
                                            button "runlots" "Create 10,000 rows" Run_lots;
                                            button "add" "Append 1,000 rows" Add;
                                            button "update" "Update every 10th row" Update;
                                            button "clear" "Clear" Clear;
                                            button "swaprows" "Swap Rows" Swap_rows |] }] }] |] }] }])
    (fun [@u] _ _ -> true)

let main (_ : < > Js.t) =
  let { data; selected }, dispatch = use_reducer (fun [@u] state action -> reducer state action) initial_state in
  tags "div"
    [%mel.obj
      { className = "container";
        children =
          [| jsx jumbotron { dispatch };
             tag "table"
               [%mel.obj
                 { className = "table table-hover table-striped test-data";
                   children =
                     tag "tbody"
                       [%mel.obj
                         { children =
                             array
                               (Array.map
                                  (fun (item : Store.row) ->
                                    jsx_keyed row { selected = selected = item.id; item; dispatch } item.id)
                                  data) }] }];
             icon "preloadicon glyphicon glyphicon-remove" |] }]

type input = { seed : int; salt : int; rows : int; repeat : int; script : string array; detail : bool }
type cell

external cell : 'a -> cell = "%identity"

let run (input : input) =
  reset ~seed:(input.seed + input.salt) ~first_id:(1 + input.salt) ~count:input.rows;
  let pick = mulberry32 input.seed in
  let host = Dom.create "div" in
  Dom.append Dom.body host;
  let root = Dom.create_root host in
  let click node = Dom.flush_sync (fun () -> Dom.click node) in
  let finish () =
    Dom.flush_sync (fun () -> Dom.unmount root);
    Dom.remove host
  in
  let out = [||] in
  let push value = ignore (Js.Array.push ~value out) in
  try
    Dom.flush_sync (fun () -> Dom.render root (jsx (component main) (Js.Obj.empty ())));
    if input.detail then push (cell (Dom.inner_html host));
    let body = Dom.query host "tbody" in
    for _ = 1 to input.repeat do
      Array.iter
        (fun op ->
          if op = "select" || op = "remove" then begin
            let count = Dom.child_count body in
            if count > 0 then begin
              let index = int_of_float (Js.Math.floor_float ((pick () [@u]) *. float_of_int count)) in
              let links = Dom.query_all (Array.unsafe_get (Dom.children body) index) "a" in
              click (Array.unsafe_get links (if op = "select" then 0 else 1))
            end
          end
          else click (Dom.query host ("#" ^ op));
          let count = Dom.child_count body in
          let text index = cell (Dom.text_content (Array.unsafe_get (Dom.children body) index)) in
          push
            (cell
               (if count = 0 then [| cell 0 |]
                else
                  [| cell count; text 0; text (count / 2); text (count - 1);
                     cell (Array.length (Dom.query_all body ".danger")) |]));
          if input.detail then push (cell (Dom.inner_html host)))
        input.script
    done;
    finish ();
    out
  with error ->
    finish ();
    raise error
