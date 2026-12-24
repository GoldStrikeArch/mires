(* The seeded program of libraries/yjs/reference.mjs. [Host] reads the input and builds the
   result. *)

open Js_of_ocaml
open Model

let mix hash value = (hash * 31) + value

let hash_bytes hash bytes =
  let hash = ref hash in
  for i = 0 to Byte_array.length bytes - 1 do
    hash := mix !hash (Byte_array.get bytes i)
  done;
  !hash

let hash_text (text : Value.text) =
  let hash = ref 0 in
  for i = 0 to text##.length - 1 do
    hash := mix !hash (int_of_float (Js.float_of_number (text##charCodeAt i)))
  done;
  !hash

let letters = Js.string "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"

type entry = { author : int; update : Byte_array.t }

type peer = {
  doc : doc;
  text : shared;
  map : shared;
  list : shared;
  mutable cursor : int;
  mutable seen : int;
}

let plain_value = function Plain value -> value | Shared _ -> raise Value.Unexpected_case
let shared_value = function Shared shared -> shared | Plain _ -> raise Value.Unexpected_case

let run input =
  let random = Random.make (Host.seed input) in
  let content = Random.make (Host.seed input + Host.salt input) in
  let int n = int_of_float (Random.next random *. float_of_int n) in
  let pick n = int_of_float (Random.next content *. float_of_int n) in
  let word length : Value.text =
    let s = ref (Js.string "") in
    for _ = 1 to length do
      s := !s##concat (letters##charAt (pick letters##.length))
    done;
    !s
  in
  let value () : Value.t =
    match int 6 with
    | 0 -> Number (float_of_int (pick 200 - 100))
    | 1 -> Number (float_of_int (pick 1000000) *. 1000.)
    | 2 -> Number ((float_of_int (pick 64) /. 8.) +. 0.125)
    | 3 -> Number ((float_of_int (pick 1000) /. 7.) +. 0.1)
    | 4 -> Bool (pick 2 = 1)
    | _ -> String (word (3 + int 6))
  in
  let random_key () = "key" ^ string_of_int (int (Host.keys input)) in

  let log = Vec.create () in
  let open_peer client_id =
    let doc = Doc.create client_id in
    Transaction.on doc "update" (fun update origin ->
        match (update, origin) with
        | Some _, Some "remote" | None, _ -> ()
        | Some update, _ -> Vec.push log { author = client_id; update });
    let text = Doc.get_text doc "text" in
    let map = Doc.get_map doc "map" in
    let list = Doc.get_list doc "list" in
    { doc; text; map; list; cursor = 0; seen = 0 }
  in
  let peers = Array.init (Host.peers input) (fun i -> open_peer (1000 + (i * 77))) in

  let sync peer =
    while peer.seen < Vec.length log do
      let { author; update } = Vec.get log peer.seen in
      if author <> peer.doc.client_id then Update.apply_update peer.doc update "remote";
      peer.seen <- peer.seen + 1
    done
  in

  let edit peer =
    let { doc; text; map; list; _ } = peer in
    let op = int 100 in
    if op < 50 then begin
      (* Typing at a cursor that sometimes jumps. *)
      if int 12 = 0 || peer.cursor > text.size then peer.cursor <- int (text.size + 1);
      let typed = word (1 + if int 10 = 0 then int 40 else int 3) in
      Ytext.insert text peer.cursor typed;
      peer.cursor <- peer.cursor + typed##.length
    end
    else if op < 62 then begin
      let length = Encoder.min_int text.size (1 + if int 8 = 0 then int 30 else int 3) in
      if length > 0 then begin
        let at = int (text.size - length + 1) in
        Ytext.delete text at length;
        peer.cursor <- at
      end
    end
    else if op < 72 then begin
      let key = random_key () in
      let value = value () in
      Ymap.set map key (Plain value)
    end
    else if op < 75 then Ymap.delete map (random_key ())
    else if op < 85 then
      Doc.transact doc (fun _ ->
          let item = make_map () in
          Yarray.insert list (int (list.size + 1)) (Vec.singleton (Shared item));
          Ymap.set item "title" (Plain (String (word (4 + int 12))));
          Ymap.set item "done" (Plain (Bool false));
          let number = float_of_int (pick 10) in
          let label = word 3 in
          let rank = float_of_int (pick 5) in
          let pinned = pick 2 = 1 in
          let fields : Value.t = Object [| ("rank", Number rank); ("pinned", Bool pinned) |] in
          Ymap.set item "tags" (Plain (Array [| Number number; String label; fields |])))
    else if op < 95 then begin
      if list.size > 0 then
        match Yarray.get list (int list.size) with
        | Some (Shared item) ->
            if int 2 = 0 then
              let is_done = match Ymap.get item "done" with Plain (Bool flag) -> flag | _ -> false in
              Ymap.set item "done" (Plain (Bool (not is_done)))
            else Ymap.set item "title" (Plain (String (word (4 + int 12))))
        | _ -> raise Value.Unexpected_case
    end
    else if list.size > 0 then Yarray.delete list (int list.size) 1
  in

  let get_js map key = Host.value (plain_value (Ymap.get map key)) in
  let plain value =
    let item = shared_value value in
    let title = get_js item "title" in
    let is_done = get_js item "done" in
    Host.array [| title; is_done; get_js item "tags" |]
  in

  for _ = 1 to Host.edits input do
    edit peers.(int (Array.length peers));
    if int (Host.sync_every input) = 0 then sync peers.(int (Array.length peers))
  done;
  Array.iter sync peers;

  let output = Host.output () in
  let bytes = ref 0 and hash = ref 0 in
  for i = 0 to Vec.length log - 1 do
    let { update; _ } = Vec.get log i in
    bytes := !bytes + Byte_array.length update;
    hash := hash_bytes !hash update
  done;
  Host.emit output [| Host.int (Vec.length log); Host.int !bytes; Host.int !hash |];

  let first = peers.(0) in
  let reader = open_peer 1 in
  Update.apply_update reader.doc (Update.encode_state_as_update first.doc) "remote";
  let report { doc; text; map; list; _ } =
    let structs = ref 0 in
    Table.iter doc.store (fun _ items -> structs := !structs + Vec.length items);
    let keys = Ymap.keys map in
    Vec.sort keys String.compare;
    let text = Ytext.to_string text in
    let entries =
      Array.map (fun key -> Host.array [| Host.string key; get_js map key |]) (Vec.to_array keys)
    in
    let list = Vec.to_array (Yarray.map list plain) in
    let state = Update.encode_state_as_update doc in
    Host.emit output
      [|
        Host.int text##.length;
        Host.int (hash_text text);
        Host.int (Array.length entries);
        Host.int (Array.length list);
        Host.int !structs;
        Host.int (Byte_array.length state);
        Host.int (hash_bytes 0 state);
        Host.int (hash_bytes 0 (Update.encode_state_vector doc));
      |];
    if Host.detail input then
      Host.emit output [| Host.text text; Host.array entries; Host.array list |]
  in
  Array.iter report peers;
  report reader;

  (* What a reconnecting peer with an old copy is sent. *)
  let late = open_peer 2 in
  for i = 0 to (Vec.length log / 2) - 1 do
    Update.apply_update late.doc (Vec.get log i).update "remote"
  done;
  let missing = Update.encode_state_as_update_to first.doc (Update.encode_state_vector late.doc) in
  Update.apply_update late.doc missing "remote";
  let state = Update.encode_state_as_update late.doc in
  Host.emit output
    [| Host.int (Byte_array.length missing); Host.int (hash_bytes 0 missing); Host.int (hash_bytes 0 state) |];
  output
