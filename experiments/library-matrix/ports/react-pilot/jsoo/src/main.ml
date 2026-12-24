(* The React pilot (libraries/react-pilot/reference.mjs) in js_of_ocaml. *)
open Js_of_ocaml
open React

class type item_props = object
  method id : int Js.readonly_prop
  method active : bool Js.t Js.readonly_prop
  method select : (int -> unit) Js.readonly_prop
end

class type app_props = object
  method count : int Js.readonly_prop
end

class type input = object
  method count : int Js.readonly_prop
  method clicks : int Js.readonly_prop
end

let effects = ref 0

let item =
  memo
    (component (fun (props : item_props Js.t) ->
         let id = props##.id and select = props##.select in
         jsxs (str "li")
           (object%js
              val className = Js.string (if Js.to_bool props##.active then "active" else "")
              val onClick = Js.wrap_callback (fun _ -> Js.Unsafe.fun_call select [| any id |])
              val children = Js.array [| str "item "; any id |]
           end)))

let app =
  component (fun (props : app_props Js.t) ->
      let count = props##.count in
      let clicks, _, update_clicks = use_state 0 in
      let selected, set_selected, _ = use_state (-1) in
      let select = use_callback set_selected [||] in
      let button = use_ref () in
      use_effect
        (fun () ->
          incr effects;
          (Js.Unsafe.get button (Js.string "current"))##.title := Js.string ("clicked " ^ string_of_int clicks))
        [| clicks |];
      let items =
        Array.init (count + clicks) (fun id ->
            jsx_keyed item
              (object%js
                 val id = id
                 val active = Js.bool (id = selected)
                 val select = select
              end)
              (any id))
      in
      jsxs (str "div")
        (object%js
           val children =
             Js.array
               [| jsx (str "button")
                    (object%js
                       val ref = button
                       val onClick = Js.wrap_callback (fun _ -> update_clicks (fun n -> n + 1))
                       val children = clicks
                    end);
                  jsx (str "ul")
                    (object%js
                       val style = object%js val height = Js.string (string_of_int count ^ "px") end
                       val children = Js.array items
                    end)
               |]
        end))

let run (input : input Js.t) =
  effects := 0;
  let document = Dom_html.document in
  let host = Dom_html.createDiv document in
  Dom.appendChild document##.body host;
  let root = create_root host in
  let query selector = Js.Opt.get (host##querySelector (Js.string selector)) (fun () -> raise Not_found) in
  Fun.protect
    ~finally:(fun () ->
      flush_sync (fun () -> unmount root);
      Dom.removeChild document##.body host)
    (fun () ->
      flush_sync (fun () -> render root (jsx app (object%js val count = input##.count end)));
      let out = new%js Js.array_empty in
      let push value = ignore (out##push value) in
      push (any host##.innerHTML);
      for i = 0 to input##.clicks - 1 do
        flush_sync (fun () -> (Js.Unsafe.coerce (query "button"))##click);
        let items = host##querySelectorAll (Js.string "li") in
        let count = items##.length in
        flush_sync (fun () ->
            Js.Opt.iter (items##item (i * 7 mod count)) (fun li -> (Js.Unsafe.coerce li)##click));
        push (any (Js.array [| any count; any (query ".active")##.textContent |]))
      done;
      push (any host##.innerHTML);
      push (any !effects);
      out)

let () = Js.export "run" (Js.wrap_callback run)
