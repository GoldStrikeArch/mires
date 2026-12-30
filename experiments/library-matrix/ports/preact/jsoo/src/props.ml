(* diff/props.js *)
open Host

let rec find name = function
  | [] -> None
  | (known, value) :: _ when String.equal known name -> Some value
  | _ :: rest -> find name rest

(* A logical clock: a handler attached after an event was first dispatched must not see that event
   while it bubbles. *)
let event_clock = ref 0

let find_listener { listeners; _ } name =
  List.find_opt (fun (listener : listener) -> String.equal listener.name name) listeners

let dispatch name node event =
  match Option.bind (state node) (fun state -> find_listener state name) with
  | None -> ()
  | Some { handler; attached; _ } ->
      let is_current =
        match event_time event with
        | Some time -> time >= attached
        | None ->
            set_event_time event !event_clock;
            incr event_clock;
            true
      in
      if is_current then Option.iter (fun handler -> handler (Vnode.options.on_event event)) handler

(* One listener per prop name serves every element, so that replacing a handler is a single store. *)
let event_proxies : proxy String_table.t = String_table.create 8

let event_proxy name =
  match String_table.find_opt event_proxies name with
  | Some proxy -> proxy
  | None ->
      let proxy = proxy (dispatch name) in
      String_table.add event_proxies name proxy;
      proxy

let state_or_default node =
  match state node with
  | Some state -> state
  | None ->
      let state = { listeners = []; attachment = None } in
      set_state node state;
      state

let listener node name =
  let state = state_or_default node in
  match find_listener state name with
  | Some listener -> listener
  | None ->
      let listener = { name; handler = None; attached = 0 } in
      state.listeners <- listener :: state.listeners;
      listener

(* [/(PointerCapture)$|Capture$/i] replaced by [$1], then the casing of built-in events. *)
let event_name name =
  let lower = String.lowercase_ascii name in
  let is_capture =
    String.ends_with ~suffix:"capture" lower && not (String.ends_with ~suffix:"pointercapture" lower)
  in
  let length = String.length name - if is_capture then String.length "capture" else 0 in
  let event = String.sub name 2 (length - 2) in
  ((if event <> "" && event.[0] < 'a' then String.lowercase_ascii event else event), is_capture)

let set_handler node name value old =
  let handler = match value with Handler handler -> Some handler | _ -> None in
  let listener = listener node name in
  listener.handler <- handler;
  match (handler, old) with
  | Some _, Some (Handler _) -> ()
  | _ ->
      listener.attached <- !event_clock;
      let event, capture = event_name name in
      let update = if Option.is_some handler then add_event_listener else remove_event_listener in
      update node event (event_proxy name) capture

let set_style node name value =
  let value = Option.value value ~default:"" in
  if String.starts_with ~prefix:"-" name then set_custom_style node name value
  else assign_style node name value

let set_styles node value old =
  match value with
  | String css -> set_css_text node css
  | _ ->
      let old =
        match old with
        | Some (String _) ->
            set_css_text node "";
            []
        | Some (Style old) -> old
        | _ -> []
      in
      let next = match value with Style next -> next | _ -> [] in
      List.iter (fun (name, _) -> if Option.is_none (find name next) then set_style node name None) old;
      List.iter
        (fun (name, value) ->
          match find name old with
          | Some known when Option.equal String.equal known value -> ()
          | _ -> set_style node name value)
        next

let is_attribute_only = function
  | "width" | "height" | "href" | "list" | "form" | "tabIndex" | "download" | "rowSpan" | "colSpan" | "role"
  | "popover" ->
      true
  | _ -> false

let assign_property node name value =
  match assign node name (match value with Null -> String "" | value -> value) with
  | () -> true
  | exception _ -> false

let set_attribute node name value =
  match value with
  | Handler _ | Style _ -> ()
  | Null -> remove_attribute node name
  | Bool false when String.length name <= 4 || name.[4] <> '-' -> remove_attribute node name
  | Bool true when String.equal name "popover" -> Host.set_attribute node name (String "")
  | value -> Host.set_attribute node name value

(* [xlink:href] and [xlinkHref] to [href], [className] to [class]. *)
let svg_name name =
  let drop count = String.sub name count (String.length name - count) in
  let name =
    if String.starts_with ~prefix:"xlink:h" name then drop 6
    else if String.starts_with ~prefix:"xlinkH" name then "h" ^ drop 6
    else name
  in
  if String.ends_with ~suffix:"sName" name then String.sub name 0 (String.length name - 4) else name

type namespace = Html | Svg

let uri = function Html -> "http://www.w3.org/1999/xhtml" | Svg -> "http://www.w3.org/2000/svg"
let namespace_of node = if String.equal (namespace_uri node) (uri Svg) then Svg else Html

let set_property node name value old namespace =
  if String.equal name "style" then set_styles node value old
  else if String.starts_with ~prefix:"on" name then set_handler node name value old
  else if namespace = Svg then set_attribute node (svg_name name) value
  else if is_attribute_only name || (not (has_property node name)) || not (assign_property node name value) then
    set_attribute node name value
