(* The seeded program of libraries/yjs/reference.mjs. [Host] reads the input and builds the
   result. *)

open Model
module Bytes = Bytes_js

let mix hash value = (hash * 31) + value

let hash_bytes hash bytes =
  let hash = ref hash in
  for i = 0 to Bytes.length bytes - 1 do
    hash := mix !hash (Bytes.get bytes i)
  done;
  !hash

let hash_string string =
  let hash = ref 0 in
  for i = 0 to String.length string - 1 do
    hash := mix !hash (Store.char_code_at string i)
  done;
  !hash

let letters = "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"

external char_at : string -> int -> string = "" [@@mel.get_index]

type entry = { author : int; update : Bytes.t }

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
  let word length =
    let s = ref "" in
    for _ = 1 to length do
      s := !s ^ char_at letters (pick (String.length letters))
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
    Transaction.on doc "update" (fun [@u] update origin ->
        match (update, origin) with
        | Some _, Some "remote" | None, _ -> ()
        | Some update, _ -> Vec.push log { author = client_id; update });
    let text = Doc.get_text doc "text" in
    let map = Doc.get_map doc "map" in
    let list = Doc.get_list doc "list" in
    { doc; text; map; list; cursor = 0; seen = 0 }
  in
  let peers = Vec.create () in
  for i = 0 to Host.peers input - 1 do
    Vec.push peers (open_peer (1000 + (i * 77)))
  done;

  let sync peer =
    while peer.seen < Vec.length log do
      let { author; update } = Vec.get log peer.seen in
      if author <> peer.doc.client_id then Update.apply_update peer.doc update "remote";
      peer.seen <- peer.seen + 1
    done
  in

  let edit { doc; text; map; list; _ } peer =
    let op = int 100 in
    if op < 50 then begin
      (* Typing at a cursor that sometimes jumps. *)
      if int 12 = 0 || peer.cursor > text.size then peer.cursor <- int (text.size + 1);
      let typed = word (1 + if int 10 = 0 then int 40 else int 3) in
      Ytext.insert text peer.cursor typed;
      peer.cursor <- peer.cursor + String.length typed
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
      Ymap.set map key (Plain (value ()))
    end
    else if op < 75 then Ymap.delete map (random_key ())
    else if op < 85 then
      Doc.transact doc (fun [@u] _ ->
          let item = make_map () in
          Yarray.insert list (int (list.size + 1)) [| Shared item |];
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
    let peer = Vec.get peers (int (Vec.length peers)) in
    edit peer peer;
    if int (Host.sync_every input) = 0 then sync (Vec.get peers (int (Vec.length peers)))
  done;
  for i = 0 to Vec.length peers - 1 do
    sync (Vec.get peers i)
  done;

  let out = Vec.create () in
  let emit row = Vec.push out (Host.array row) in
  let bytes = ref 0 and hash = ref 0 in
  for i = 0 to Vec.length log - 1 do
    let { update; _ } = Vec.get log i in
    bytes := !bytes + Bytes.length update;
    hash := hash_bytes !hash update
  done;
  emit [| Host.int (Vec.length log); Host.int !bytes; Host.int !hash |];

  let first = Vec.get peers 0 in
  let reader = open_peer 1 in
  Update.apply_update reader.doc (Update.encode_state_as_update first.doc) "remote";
  let report { doc; text; map; list; _ } =
    let structs = ref 0 in
    Table.iter doc.store (fun items _ -> structs := !structs + Vec.length items);
    let keys = Ymap.keys map in
    Vec.sort keys (fun [@u] a b -> String.compare a b);
    let text = Ytext.to_string text in
    let entries = Vec.create () in
    for i = 0 to Vec.length keys - 1 do
      let key = Vec.get keys i in
      Vec.push entries (Host.array [| Host.string key; get_js map key |])
    done;
    let list = Yarray.map list (fun [@u] value -> plain value) in
    let state = Update.encode_state_as_update doc in
    emit
      [|
        Host.int (String.length text);
        Host.int (hash_string text);
        Host.int (Vec.length entries);
        Host.int (Vec.length list);
        Host.int !structs;
        Host.int (Bytes.length state);
        Host.int (hash_bytes 0 state);
        Host.int (hash_bytes 0 (Update.encode_state_vector doc));
      |];
    if Host.detail input then emit [| Host.string text; Host.array entries; Host.array list |]
  in
  for i = 0 to Vec.length peers - 1 do
    report (Vec.get peers i)
  done;
  report reader;

  (* What a reconnecting peer with an old copy is sent. *)
  let late = open_peer 2 in
  for i = 0 to (Vec.length log / 2) - 1 do
    Update.apply_update late.doc (Vec.get log i).update "remote"
  done;
  let missing = Update.encode_state_as_update_to first.doc (Update.encode_state_vector late.doc) in
  Update.apply_update late.doc missing "remote";
  let state = Update.encode_state_as_update late.doc in
  emit [| Host.int (Bytes.length missing); Host.int (hash_bytes 0 missing); Host.int (hash_bytes 0 state) |];
  out
