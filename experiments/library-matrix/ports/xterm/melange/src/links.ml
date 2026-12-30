(* OSC 8 links and the markers that keep track of the rows they are on. *)

open Host
module Int_map = Map.Make (Int)
module Text_map = Map.Make (Text)

type marker = { mutable line : int; link : link }

and link = {
  id : int;
  uri : Text.t;
  key : Text.t option;  (** [id;;uri], for links that name an id. *)
  mutable lines : marker list;
}

(** Every link that is still on a row. *)
type t = {
  mutable by_key : link Text_map.t;
  mutable by_id : link Int_map.t;
  mutable next_id : int;
}

let create () = { by_key = Text_map.empty; by_id = Int_map.empty; next_id = 1 }
let count links = Int_map.cardinal links.by_id

(** In the order of their creation. *)
let iter f links = Int_map.iter (fun _ link -> f link) links.by_id

let remove_marker links marker =
  let link = marker.link in
  link.lines <- List.filter (fun other -> other != marker) link.lines;
  if link.lines = [] then begin
    Option.iter (fun key -> links.by_key <- Text_map.remove key links.by_key) link.key;
    links.by_id <- Int_map.remove link.id links.by_id
  end

(** The markers of one buffer. *)
module Markers = struct
  type links = t
  type t = { mutable markers : marker list; links : links }

  let create links = { markers = []; links }
  let count t = List.length t.markers

  let add t line link =
    let marker = { line; link } in
    t.markers <- marker :: t.markers;
    marker

  let dispose_if t test =
    if List.exists test t.markers then begin
      let disposed, left = List.partition test t.markers in
      t.markers <- left;
      List.iter
        (fun marker ->
          marker.line <- -1;
          remove_marker t.links marker)
        disposed
    end

  let clear_line t line = dispose_if t (fun marker -> marker.line = line)
  let clear t = dispose_if t (fun _ -> true)

  (** Moves the markers from [index] on. *)
  let move t ~index ~by =
    List.iter (fun marker -> if marker.line >= index then marker.line <- marker.line + by) t.markers

  let observer t : Circular_list.observer =
    {
      on_trim =
        (fun amount ->
          move t ~index:0 ~by:(-amount);
          dispose_if t (fun marker -> marker.line < 0));
      on_insert = (fun ~index ~amount -> move t ~index ~by:amount);
      on_delete =
        (fun ~index ~amount ->
          dispose_if t (fun marker -> marker.line >= index && marker.line < index + amount);
          move t ~index ~by:(-amount));
    }
end

let add_marker markers link row = link.lines <- link.lines @ [ Markers.add markers row link ]

(** Marks a row as part of a link unless it already is. *)
let add_line links markers id row =
  match Int_map.find_opt id links.by_id with
  | Some link when not (List.exists (fun marker -> marker.line = row) link.lines) -> add_marker markers link row
  | _ -> ()

(** Registers a link on a row and returns its id; a link with a known id and URI is reused. *)
let register links markers ~id ~uri ~row =
  let key = Option.map (fun id -> Text.append id (Text.append (Text.of_string ";;") uri)) id in
  match Option.bind key (fun key -> Text_map.find_opt key links.by_key) with
  | Some { id; _ } ->
      add_line links markers id row;
      id
  | None ->
      let link = { id = links.next_id; uri; key; lines = [] } in
      links.next_id <- links.next_id + 1;
      add_marker markers link row;
      Option.iter (fun key -> links.by_key <- Text_map.add key link links.by_key) key;
      links.by_id <- Int_map.add link.id link links.by_id;
      link.id
