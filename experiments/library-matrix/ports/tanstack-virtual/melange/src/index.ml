(* The "variable" list of the TanStack Virtual documentation and its seeded user, after
   libraries/tanstack-virtual/reference.mjs. *)
open React

let mulberry32 seed =
  let state = Stdlib.ref seed in
  fun [@u] () ->
    state := !state + 0x6d2b79f5;
    let s = !state in
    let t = Js.Math.imul (s lxor (s lsr 15)) (1 lor s) in
    let t = (t + Js.Math.imul (t lxor (t lsr 7)) (61 lor t)) lxor t in
    let bits = float_of_int (t lxor (t lsr 14)) in
    (if bits < 0. then bits +. 4294967296. else bits) /. 4294967296.

let mix hash value = int_of_float (float_of_int (Js.Math.imul hash 31) +. value)

type list_props = {
  sizes : float array;
  initial_count : int;
  chunk : int;
  height : float;
  overscan : int;
  handle : Virtualizer.t option Stdlib.ref;
}

let px value = Js.Float.toString value ^ "px"
let keep_scroll = fun [@u] _ _ _ -> false

let row (item : Virtualizer.virtual_item) =
  tag_keyed "div"
    [%mel.obj
      { className = (if item.index mod 2 <> 0 then "odd" else "even");
        style =
          [%mel.obj
            { position = "absolute";
              top = 0;
              left = 0;
              width = "100%";
              height = px item.size;
              transform = "translateY(" ^ Js.Float.toString item.start ^ "px)" }];
        children = "Row " ^ string_of_int item.index }]
    item.index

let list { sizes; initial_count; chunk; height; overscan; handle } =
  let parent_ref = use_ref Js.Nullable.null in
  let count, set_count = use_state (fun () -> initial_count) in
  let virtualizer =
    Use_virtualizer.use_virtualizer
      { count;
        get_scroll_element = (fun [@u] () -> Js.Nullable.toOption parent_ref.current);
        estimate_size = (fun [@u] index -> Array.unsafe_get sizes index);
        overscan = Some overscan;
        initial_offset = None;
        on_change = None }
  in
  virtualizer.should_adjust_scroll_position_on_item_size_change <- Some keep_scroll;
  handle := Some virtualizer;
  tags "div"
    [%mel.obj
      { className = "app";
        children =
          [| tag "button"
               [%mel.obj
                 { _type = "button";
                   onClick = (fun () -> set_count (fun value -> value + chunk) [@u]);
                   children = "Load more" }];
             tag "div"
               [%mel.obj
                 { ref = parent_ref;
                   className = "list";
                   style = [%mel.obj { height = px height; width = "400px"; overflow = "auto" }];
                   children =
                     tag "div"
                       [%mel.obj
                         { style =
                             [%mel.obj
                               { height = px (Virtualizer.get_total_size virtualizer);
                                 width = "100%";
                                 position = "relative" }];
                           children = Array.map row (Virtualizer.get_virtual_items virtualizer) }] }] |] }]

type input = {
  seed : int;
  salt : int;
  count : int;
  chunk : int;
  grows : int;
  height : float;
  overscan : int;
  steps : int;
  detail : bool;
}

type entry

external entry : 'a -> entry = "%identity"

let align_of index : Virtualizer.align = match index with 0 -> Start | 1 -> Center | 2 -> End | _ -> Auto
let align_name (align : Virtualizer.align) =
  match align with Start -> "start" | Center -> "center" | End -> "end" | Auto -> "auto"

let some option = match option with Some value -> value | None -> raise Not_found

let run (input : input) =
  let { count; chunk; grows; height; overscan; steps; _ } = input in
  let random = mulberry32 input.seed in
  let int n = int_of_float ((random () [@u]) *. float_of_int n) in
  let content = mulberry32 (input.seed + input.salt) in
  let sizes = Array.init (count + (chunk * grows)) (fun _ -> 24. +. Js.Math.floor_float ((content () [@u]) *. 57.)) in
  let handle = Stdlib.ref None in
  let host = Dom.create "div" in
  Dom.append Dom.body host;
  let root = Dom.create_root host in
  let finish () =
    Dom.flush_sync (fun [@u] () -> Dom.unmount root);
    Dom.remove host
  in
  let out = [||] in
  let push value = ignore (Js.Array.push ~value out) in
  try
    Dom.flush_sync (fun [@u] () ->
        Dom.render root (jsx (component list) { sizes; initial_count = count; chunk; height; overscan; handle }));
    let button = Dom.query host "button" in
    let list = Dom.query host ".list" in
    let virtualizer = some !handle in
    let hash = Stdlib.ref 0 in
    let rendered = Stdlib.ref 0 in
    let rows = Stdlib.ref count in
    let look () =
      let items = Virtualizer.get_virtual_items virtualizer in
      rendered := !rendered + Array.length items;
      for i = 0 to Array.length items - 1 do
        let item = Array.unsafe_get items i in
        hash := mix (mix (mix !hash (float_of_int item.index)) item.start) item.size
      done
    in
    let scroll_to top =
      Dom.set_scroll_top list top;
      Dom.dispatch list (Dom.event "scroll");
      look ()
    in
    look ();
    if input.detail then push (entry (Dom.inner_html host));
    for step = 0 to steps - 1 do
      let op = int 100 in
      if op < 35 then begin
        let reach = Virtualizer.get_total_size virtualizer -. height -. 8. in
        scroll_to (8. +. Js.Math.floor_float ((random () [@u]) *. reach))
      end
      else if op < 65 then begin
        let direction = if int 2 = 0 then 1. else -1. in
        for _ = 1 to 4 + int 8 do
          let top = Dom.scroll_top list in
          scroll_to (top +. (direction *. float_of_int (8 + int 120)))
        done
      end
      else if op < 85 then begin
        let items = Virtualizer.get_virtual_items virtualizer in
        let changes = 1 + int 6 in
        Dom.flush_sync (fun [@u] () ->
            for _ = 1 to changes do
              let index = (Array.unsafe_get items (int (Array.length items))).index in
              Virtualizer.resize_item virtualizer index (float_of_int (24 + int 120))
            done);
        look ()
      end
      else if op < 95 then begin
        let index = int !rows in
        let align = align_of (int 4) in
        let offset, align = some (Virtualizer.get_offset_for_index virtualizer index align) in
        hash := mix !hash (float_of_int (String.length (align_name align)));
        scroll_to (Js.Math.floor_float offset)
      end
      else if op < 98 then begin
        if !rows < Array.length sizes then begin
          rows := !rows + chunk;
          Dom.flush_sync (fun [@u] () -> Dom.click button);
          look ()
        end
      end
      else begin
        Dom.flush_sync (fun [@u] () -> Virtualizer.measure virtualizer);
        look ()
      end;
      if input.detail || step mod 50 = 49 then begin
        let items = Virtualizer.get_virtual_items virtualizer in
        push
          (entry
             ( op, !rows,
               (Array.unsafe_get items 0).index,
               (Array.unsafe_get items (Array.length items - 1)).index,
               Virtualizer.get_total_size virtualizer,
               virtualizer.scroll_offset,
               Dom.scroll_top list,
               !hash ))
      end;
      if input.detail then push (entry (Dom.inner_html host))
    done;
    push (entry (!rendered, !hash));
    finish ();
    out
  with error ->
    finish ();
    raise error
