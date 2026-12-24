(* The "variable" list of the TanStack Virtual documentation and its seeded user, after
   libraries/tanstack-virtual/reference.mjs. *)
open Js_of_ocaml
open React

(* js_of_ocaml ints are 32-bit and `*` wraps like Math.imul. *)
let mulberry32 seed =
  let state = Stdlib.ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = (s lxor (s lsr 15)) * (1 lor s) in
    let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let mix hash value = int_of_float (float_of_int (hash * 31) +. value)

class type list_props = object
  method sizes : float array Js.readonly_prop
  method initialCount : int Js.readonly_prop
  method chunk : int Js.readonly_prop
  method height : float Js.readonly_prop
  method overscan : int Js.readonly_prop
  method handle : Virtualizer.t option Stdlib.ref Js.readonly_prop
end

class type input = object
  method seed : int Js.readonly_prop
  method salt : int Js.readonly_prop
  method count : int Js.readonly_prop
  method chunk : int Js.readonly_prop
  method grows : int Js.readonly_prop
  method height : float Js.readonly_prop
  method overscan : int Js.readonly_prop
  method steps : int Js.readonly_prop
  method detail : bool Js.t Js.readonly_prop
end

let number (value : float) = (Js.float value)##toString
let px value = (number value)##concat (Js.string "px")
let keep_scroll _ _ _ = false

let row (item : Virtualizer.virtual_item) =
  jsx_keyed (str "div")
    (object%js
       val className = Js.string (if item.index mod 2 <> 0 then "odd" else "even")

       val style =
         object%js
           val position = Js.string "absolute"
           val top = 0
           val left = 0
           val width = Js.string "100%"
           val height = px item.size
           val transform = (Js.string "translateY(")##concat_2 (number item.start) (Js.string "px)")
         end

       val children = Js.string ("Row " ^ string_of_int item.index)
    end)
    (any item.index)

let list =
  component (fun (props : list_props Js.t) ->
      let sizes = props##.sizes and chunk = props##.chunk and handle = props##.handle in
      let parent_ref = use_ref Js.null in
      let count, set_count = use_state (fun () -> props##.initialCount) in
      let virtualizer =
        Use_virtualizer.use_virtualizer
          { count;
            get_scroll_element = (fun () -> Js.Opt.to_option (current parent_ref));
            estimate_size = (fun index -> Array.unsafe_get sizes index);
            overscan = Some props##.overscan;
            initial_offset = None;
            on_change = None }
      in
      virtualizer.should_adjust_scroll_position_on_item_size_change <- Some keep_scroll;
      handle := Some virtualizer;
      let load_more =
        jsx (str "button")
          (object%js
             val _type = Js.string "button"
             val onClick = Js.wrap_callback (fun _ -> update set_count (fun value -> value + chunk))
             val children = Js.string "Load more"
          end)
      in
      let total_size = Virtualizer.get_total_size virtualizer in
      let rows = Array.map row (Virtualizer.get_virtual_items virtualizer) in
      let sizer =
        jsx (str "div")
          (object%js
             val style =
               object%js
                 val height = px total_size
                 val width = Js.string "100%"
                 val position = Js.string "relative"
               end

             val children = Js.array rows
          end)
      in
      let scroller =
        jsx (str "div")
          (object%js
             val ref = parent_ref
             val className = Js.string "list"

             val style =
               object%js
                 val height = px props##.height
                 val width = Js.string "400px"
                 val overflow = Js.string "auto"
               end

             val children = sizer
          end)
      in
      jsxs (str "div")
        (object%js
           val className = Js.string "app"
           val children = Js.array [| load_more; scroller |]
        end))

let align_of index : Virtualizer.align = match index with 0 -> Start | 1 -> Center | 2 -> End | _ -> Auto

let align_name (align : Virtualizer.align) =
  match align with Start -> "start" | Center -> "center" | End -> "end" | Auto -> "auto"

let query (host : Page.node) selector : Page.node =
  Js.Opt.get (host##querySelector (Js.string selector)) (fun () -> raise Not_found)

let run (input : input Js.t) =
  let count = input##.count and chunk = input##.chunk and height = input##.height in
  let detail = Js.to_bool input##.detail in
  let random = mulberry32 input##.seed in
  let int n = int_of_float (random () *. float_of_int n) in
  let content = mulberry32 (input##.seed + input##.salt) in
  let sizes = Array.init (count + (chunk * input##.grows)) (fun _ -> 24. +. Float.floor (content () *. 57.)) in
  let handle = Stdlib.ref None in
  let document = Dom_html.document in
  let host = (Dom_html.createDiv document :> Page.node) in
  Dom.appendChild document##.body host;
  let root = create_root host in
  Fun.protect
    ~finally:(fun () ->
      flush_sync (fun () -> unmount root);
      Dom.removeChild document##.body host)
    (fun () ->
      flush_sync (fun () ->
          render root
            (jsx list
               (object%js
                  val sizes = sizes
                  val initialCount = count
                  val chunk = chunk
                  val height = height
                  val overscan = input##.overscan
                  val handle = handle
               end)));
      let out = new%js Js.array_empty in
      let push value = ignore (out##push value) in
      let button = query host "button" in
      let list = query host ".list" in
      let virtualizer = Option.get !handle in
      let hash = Stdlib.ref 0 in
      let rendered = Stdlib.ref 0 in
      let rows = Stdlib.ref count in
      let look () =
        let items = Virtualizer.get_virtual_items virtualizer in
        rendered := !rendered + Array.length items;
        Array.iter
          (fun (item : Virtualizer.virtual_item) ->
            hash := mix (mix (mix !hash (float_of_int item.index)) item.start) item.size)
          items
      in
      let scroll_to top =
        Page.set_scroll_top list top;
        Page.dispatch_event list "scroll";
        look ()
      in
      look ();
      if detail then push (any host##.innerHTML);
      for step = 0 to input##.steps - 1 do
        let op = int 100 in
        if op < 35 then begin
          let reach = Virtualizer.get_total_size virtualizer -. height -. 8. in
          scroll_to (8. +. Float.floor (random () *. reach))
        end
        else if op < 65 then begin
          let direction = if int 2 = 0 then 1. else -1. in
          for _ = 1 to 4 + int 8 do
            let top = Page.scroll_top list in
            scroll_to (top +. (direction *. float_of_int (8 + int 120)))
          done
        end
        else if op < 85 then begin
          let items = Virtualizer.get_virtual_items virtualizer in
          let changes = 1 + int 6 in
          flush_sync (fun () ->
              for _ = 1 to changes do
                let index = items.(int (Array.length items)).index in
                Virtualizer.resize_item virtualizer index (float_of_int (24 + int 120))
              done);
          look ()
        end
        else if op < 95 then begin
          let index = int !rows in
          let align = align_of (int 4) in
          let offset, align = Option.get (Virtualizer.get_offset_for_index virtualizer index align) in
          hash := mix !hash (float_of_int (String.length (align_name align)));
          scroll_to (Float.floor offset)
        end
        else if op < 98 then begin
          if !rows < Array.length sizes then begin
            rows := !rows + chunk;
            flush_sync (fun () -> (Js.Unsafe.coerce button)##click);
            look ()
          end
        end
        else begin
          flush_sync (fun () -> Virtualizer.measure virtualizer);
          look ()
        end;
        if detail || step mod 50 = 49 then begin
          let items = Virtualizer.get_virtual_items virtualizer in
          let total_size = Virtualizer.get_total_size virtualizer in
          push
            (any
               (Js.array
                  [| any op; any !rows; any items.(0).index;
                     any items.(Array.length items - 1).index;
                     any total_size;
                     any (Js.Opt.option virtualizer.scroll_offset);
                     any (Page.scroll_top list);
                     any !hash |]))
        end;
        if detail then push (any host##.innerHTML)
      done;
      push (any (Js.array [| any !rendered; any !hash |]));
      out)

let () = Js.export "run" (Js.wrap_callback run)
