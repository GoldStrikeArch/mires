(* The keyed `react-hooks` entry of js-framework-benchmark in js_of_ocaml: the four components and
   the driver of libraries/js-framework/reference.mjs. *)
open Js_of_ocaml
open React
open Store

class type row_props = object
  method selected : bool Js.t Js.readonly_prop
  method item : row Js.readonly_prop
  method dispatch : action dispatch Js.readonly_prop
end

class type button_props = object
  method id : Js.js_string Js.t Js.readonly_prop
  method title : Js.js_string Js.t Js.readonly_prop
  method cb : any Js.readonly_prop
end

class type jumbotron_props = object
  method dispatch : action dispatch Js.readonly_prop
end

class type input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method rows : int Js.readonly_prop
  method repeat : int Js.readonly_prop
  method script : Js.js_string Js.t Js.js_array Js.t Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let icon class_name =
  jsx (str "span") (Js.Unsafe.obj [| ("className", class_name); ("aria-hidden", str "true") |])

let row =
  memo
    (fun (props : row_props Js.t) ->
      let item = props##.item and set = props##.dispatch in
      jsxs (str "tr")
        (object%js
           val className = Js.string (if Js.to_bool props##.selected then "danger" else "")
           val children =
             Js.array
               [| jsx (str "td")
                    (object%js
                       val className = Js.string "col-md-1"
                       val children = item.id
                    end);
                  jsx (str "td")
                    (object%js
                       val className = Js.string "col-md-4"
                       val children =
                         jsx (str "a")
                           (object%js
                              val onClick = Js.wrap_callback (fun _ -> dispatch set (Select item.id))
                              val children = Js.string item.label
                           end)
                    end);
                  jsx (str "td")
                    (object%js
                       val className = Js.string "col-md-1"
                       val children =
                         jsx (str "a")
                           (object%js
                              val onClick = Js.wrap_callback (fun _ -> dispatch set (Remove item.id))
                              val children = icon (str "glyphicon glyphicon-remove")
                           end)
                    end);
                  jsx (str "td") (object%js val className = Js.string "col-md-6" end)
               |]
        end))
    (fun prev next -> prev##.selected == next##.selected && prev##.item == next##.item)

let button =
  component (fun (props : button_props Js.t) ->
      jsx (str "div")
        (object%js
           val className = Js.string "col-sm-6 smallpad"
           val children =
             jsx (str "button")
               (object%js
                  val _type = Js.string "button"
                  val className = Js.string "btn btn-primary btn-block"
                  val id = props##.id
                  val onClick = props##.cb
                  val children = props##.title
               end)
        end))

let jumbotron =
  memo
    (fun (props : jumbotron_props Js.t) ->
      let set = props##.dispatch in
      let button id title action =
        jsx button
          (object%js
             val id = Js.string id
             val title = Js.string title
             val cb = Js.wrap_callback (fun _ -> dispatch set action)
          end)
      in
      jsx (str "div")
        (object%js
           val className = Js.string "jumbotron"
           val children =
             jsxs (str "div")
               (object%js
                  val className = Js.string "row"
                  val children =
                    Js.array
                      [| jsx (str "div")
                           (object%js
                              val className = Js.string "col-md-6"
                              val children =
                                jsx (str "h1") (object%js val children = Js.string "React Hooks keyed" end)
                           end);
                         jsx (str "div")
                           (object%js
                              val className = Js.string "col-md-6"
                              val children =
                                jsxs (str "div")
                                  (object%js
                                     val className = Js.string "row"
                                     val children =
                                       Js.array
                                         [| button "run" "Create 1,000 rows" Run;
                                            button "runlots" "Create 10,000 rows" Run_lots;
                                            button "add" "Append 1,000 rows" Add;
                                            button "update" "Update every 10th row" Update;
                                            button "clear" "Clear" Clear;
                                            button "swaprows" "Swap Rows" Swap_rows |]
                                  end)
                           end)
                      |]
               end)
        end))
    (fun _ _ -> true)

let store = any (Js.wrap_callback reducer)

let main =
  component (fun _ ->
      let { data; selected }, dispatch = use_reducer store initial_state in
      let rows =
        Array.map
          (fun (item : Store.row) ->
            jsx_keyed row
              (object%js
                 val item = item
                 val selected = Js.bool (selected = item.id)
                 val dispatch = dispatch
              end)
              (any item.id))
          data
      in
      jsxs (str "div")
        (object%js
           val className = Js.string "container"
           val children =
             Js.array
               [| jsx jumbotron (object%js val dispatch = dispatch end);
                  jsx (str "table")
                    (object%js
                       val className = Js.string "table table-hover table-striped test-data"
                       val children = jsx (str "tbody") (object%js val children = Js.array rows end)
                    end);
                  icon (str "preloadicon glyphicon glyphicon-remove")
               |]
        end))

let query node selector = Js.Opt.get (node##querySelector (Js.string selector)) (fun () -> raise Not_found)

let run (input : input Js.t) =
  let detail = Js.to_bool input##.detail in
  reset ~seed:(input##.seed + input##.salt) ~first_id:(1 + input##.salt) ~count:input##.rows;
  let pick = mulberry32 input##.seed in
  let document = Dom_html.document in
  let host = Dom_html.createDiv document in
  Dom.appendChild document##.body host;
  let root = create_root host in
  let click node = flush_sync (fun () -> (Js.Unsafe.coerce node)##click) in
  Fun.protect
    ~finally:(fun () ->
      flush_sync (fun () -> unmount root);
      Dom.removeChild document##.body host)
    (fun () ->
      flush_sync (fun () -> render root (jsx main (object%js end)));
      let out = new%js Js.array_empty in
      let push value = ignore (out##push value) in
      if detail then push (any host##.innerHTML);
      let body = query host "tbody" in
      let child index = Js.Unsafe.get (Js.Unsafe.coerce body)##.children index in
      let count_rows () : int = (Js.Unsafe.coerce body)##.childElementCount in
      let script = Array.map Js.to_string (Js.to_array input##.script) in
      for _ = 1 to input##.repeat do
        Array.iter
          (fun op ->
            if String.equal op "select" || String.equal op "remove" then begin
              let count = count_rows () in
              if count > 0 then begin
                let index = int_of_float (Float.floor (pick () *. float_of_int count)) in
                let links = (child index)##querySelectorAll (Js.string "a") in
                click (Js.Unsafe.get links (if String.equal op "select" then 0 else 1))
              end
            end
            else click (query host ("#" ^ op));
            let count = count_rows () in
            let text index = any (child index)##.textContent in
            push
              (any
                 (Js.array
                    (if count = 0 then [| any 0 |]
                     else
                       [| any count; text 0; text (count / 2); text (count - 1);
                          any (body##querySelectorAll (Js.string ".danger"))##.length |])));
            if detail then push (any host##.innerHTML))
          script
      done;
      out)

let () = Js.export "run" (Js.wrap_callback run)
