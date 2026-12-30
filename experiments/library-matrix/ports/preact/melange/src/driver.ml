(* The driver of libraries/preact/app.mjs. *)

type input = {
  seed : int;
  salt : int;
  rows : int;
  depth : int;
  breadth : int;
  text : string;
  repeat : int;
  script : string array;
  detail : bool;
}

type entry = Number of int | Text of Host.text | List of entry list

let sampled = 8

let describe : Page.mutation -> string = function
  | Child_list { target; added; removed } ->
      String.concat "" [ Page.node_name target; "+"; string_of_int added; "-"; string_of_int removed ]
  | Attributes { target; name } -> Page.node_name target ^ "@" ^ name
  | Character_data { target } -> "~" ^ Host.data target

(* Preact hands over its flushes; the driver runs them once the event has been dispatched. *)
let rerender : (unit -> unit) option ref = ref None
let effects : (unit -> unit) option ref = ref None

let () =
  Vnode.options.debounce_rendering <- (fun flush -> rerender := Some flush);
  Vnode.options.request_animation_frame <- (fun flush -> effects := Some flush)

let rec settle () =
  let run pending flush =
    pending := None;
    flush ();
    settle ()
  in
  match (!rerender, !effects) with
  | Some flush, _ -> run rerender flush
  | None, Some flush -> run effects flush
  | None, None -> ()

let id_of row = Option.fold (Host.first_child row) ~none:(Host.text "") ~some:Page.text_content

let run input =
  Store.seed (input.seed + input.salt) (1 + input.salt);
  Queue.clear Journal.entries;
  let next = Random.mulberry32 input.seed in
  let host = Page.append_container () in
  let root = Render.create_root host in
  let mounts = ref 0 in
  let mount () =
    incr mounts;
    let hint = "mount " ^ string_of_int !mounts in
    Render.render (App.app { size = input.rows; depth = input.depth; breadth = input.breadth; hint }) root
  in
  let click_any selector =
    let nodes = Page.query_all host selector in
    let count = Page.length nodes in
    if count > 0 then Page.click (Page.item nodes (Random.below next count))
  in
  let perform = function
    | "select" -> click_any ".col-md-4 a"
    | "remove" -> click_any ".col-md-1 a"
    | "bump" -> click_any ".bump"
    | "toggle" -> click_any ".toggle"
    | "fuse" -> click_any ".fuse"
    | "retry" -> click_any ".retry"
    | "type" -> Page.type_text (Page.query host "#text") input.text
    | "render" -> mount ()
    | "remount" ->
        Render.render Empty root;
        mount ()
    | id -> Page.click (Page.query host ("#" ^ id))
  in
  let out = Queue.create () in
  let observer = if input.detail then Some (Page.observe host) else None in
  let table_rows () = Page.children (Page.query host "tbody") in
  let report before =
    let rows = table_rows () in
    let count = Page.length rows in
    let is_kept (node, id) = Page.is_connected node && Host.same_text (id_of node) id in
    let kept = List.length (List.filter is_kept before) in
    let selected = Page.length (Page.query_all host ".danger") in
    let counts = List.map (fun n -> Number n) [ count; kept; selected; Queue.length Journal.entries ] in
    let text index = Text (Page.text_content (Page.item rows index)) in
    let texts = if count > 0 then List.map text [ 0; count / 2; count - 1 ] else [] in
    Queue.add (List (counts @ texts)) out;
    Option.iter
      (fun observer ->
        Queue.add (Text (Page.inner_html host)) out;
        let records = List.map describe (Page.take_records observer) in
        Queue.add (Text (Host.text (String.concat " " records))) out)
      observer
  in
  let sample_rows () =
    let rows = table_rows () in
    let count = Page.length rows in
    List.init (min sampled count) (fun i ->
        let node = Page.item rows (i * count / sampled) in
        (node, id_of node))
  in
  let play () =
    mount ();
    settle ();
    report [];
    for _ = 1 to input.repeat do
      Array.iter
        (fun step ->
          let before = sample_rows () in
          perform step;
          settle ();
          report before)
        input.script
    done;
    Queue.add (Number (Int32.to_int (Random.hash_text 0l (Page.inner_html host)))) out
  in
  let clean_up () =
    Render.render Empty root;
    settle ();
    Option.iter Page.disconnect observer;
    Host.remove host
  in
  (match play () with
  | () -> clean_up ()
  | exception error ->
      clean_up ();
      raise error);

  let journal = List.map Host.text (List.of_seq (Queue.to_seq Journal.entries)) in
  let hash = List.fold_left Random.hash_text 0l journal in
  let left = if Option.is_some (Host.first_child host) then 1 else 0 in
  Queue.add (List [ Number left; Number (List.length journal); Number (Int32.to_int hash) ]) out;
  if input.detail then Queue.add (List (List.map (fun entry -> Text entry) journal)) out;
  List.of_seq (Queue.to_seq out)
