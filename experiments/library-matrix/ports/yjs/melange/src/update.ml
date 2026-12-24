(* encoding.js: update format V1. *)

open Model

type struct_refs = { mutable next : int; refs : item Vec.t }

let read_id decoder =
  let client = Decoder.read_var_uint decoder in
  let clock = Decoder.read_var_uint decoder in
  { client; clock }

let read_type decoder =
  match Decoder.read_var_uint decoder with
  | 0 -> make_list ()
  | 1 -> make_map ()
  | 2 -> make_text ()
  | _ -> raise Value.Unexpected_case

let read_content decoder info =
  match info land 31 with
  | 1 -> Deleted { len = Decoder.read_var_uint decoder }
  | 4 -> Str { str = Decoder.read_var_string decoder }
  | 7 -> Type (read_type decoder)
  | 8 ->
      let length = Decoder.read_var_uint decoder in
      let arr = Vec.create () in
      for _ = 1 to length do
        Vec.push arr (Decoder.read_any decoder)
      done;
      Any { arr }
  | _ -> raise Value.Unexpected_case

let read_item decoder doc id info =
  let origin = if info land 128 = 128 then Some (read_id decoder) else None in
  let right_origin = if info land 64 = 64 then Some (read_id decoder) else None in
  let has_parent_info = info land 192 = 0 in
  let parent = ref None and parent_id = ref None in
  if has_parent_info then
    if Decoder.read_var_uint decoder = 1 then begin
      (* The program defines every root type before it applies an update. *)
      parent := Table.find doc.share (Decoder.read_var_string decoder);
      if !parent == None then raise Value.Unexpected_case
    end
    else parent_id := Some (read_id decoder);
  let parent_sub =
    if has_parent_info && info land 32 = 32 then Some (Decoder.read_var_string decoder) else None
  in
  let content = read_content decoder info in
  let item = make_item id None origin None right_origin !parent parent_sub content in
  item.parent_id <- !parent_id;
  item

let read_clients_struct_refs decoder doc =
  let client_refs = Table.create () in
  for _ = 1 to Decoder.read_var_uint decoder do
    let number_of_structs = Decoder.read_var_uint decoder in
    let client = Decoder.read_var_uint decoder in
    let clock = ref (Decoder.read_var_uint decoder) in
    let refs = Vec.create () in
    Table.set client_refs client { next = 0; refs };
    for _ = 1 to number_of_structs do
      let info = Decoder.read_uint8 decoder in
      let id = { client; clock = !clock } in
      let struct_ =
        if info land 31 = 0 then make_collected id (Decoder.read_var_uint decoder)
        else read_item decoder doc id info
      in
      Vec.push refs struct_;
      clock := !clock + struct_.length
    done
  done;
  client_refs

(* Upstream keeps structs that depend on an unknown update for later. This program delivers the
   updates in order, so there are none. *)
exception Pending_structs

let has_next target = target.next < Vec.length target.refs

let next_struct target =
  let struct_ = Vec.get target.refs target.next in
  target.next <- target.next + 1;
  struct_

let integrate_structs transaction store client_refs =
  let stack = Vec.create () in
  (* the highest client id is last and taken first *)
  let ids = Table.array_of (Table.keys client_refs) in
  Vec.sort ids (fun [@u] a b -> a - b);
  let rec next_target () =
    if Vec.length ids = 0 then None
    else
      match Table.find client_refs (Vec.last ids) with
      | Some target when has_next target -> Some target
      | _ ->
          ignore (Vec.pop ids);
          next_target ()
  in
  (* caching the state because it is used very often *)
  let state = Table.create () in
  let target = ref (next_target ()) in
  let head = ref (match !target with Some target -> Some (next_struct target) | None -> None) in
  let running = ref true in
  while !running do
    match !head with
    | None -> running := false
    | Some struct_ -> (
        let client = struct_.id.client in
        let local_clock = Table.find_or_add state client (fun [@u] () -> Store.get_state store client) in
        let offset = local_clock - struct_.id.clock in
        (* an update from the same client is missing *)
        if offset < 0 then raise Pending_structs;
        match Item.get_missing struct_ transaction store with
        | Some missing -> (
            Vec.push stack struct_;
            (* continue with the struct that has to come first *)
            match Table.find client_refs missing with
            | Some target when has_next target -> head := Some (next_struct target)
            | _ -> raise Pending_structs)
        | None -> (
            if offset = 0 || offset < struct_.length then begin
              Item.integrate struct_ transaction offset;
              Table.set state client (struct_.id.clock + struct_.length)
            end;
            if Vec.length stack > 0 then head := Some (Vec.pop stack)
            else
              match !target with
              | Some current when has_next current -> head := Some (next_struct current)
              | _ -> (
                  target := next_target ();
                  match !target with
                  | Some next -> head := Some (next_struct next)
                  | None -> head := None)))
  done

let read_and_apply_delete_set decoder transaction store =
  for _ = 1 to Decoder.read_var_uint decoder do
    let client = Decoder.read_var_uint decoder in
    let number_of_deletes = Decoder.read_var_uint decoder in
    let structs = match Table.find store client with Some structs -> structs | None -> Vec.create () in
    let state = Store.get_state store client in
    for _ = 1 to number_of_deletes do
      let clock = Decoder.read_var_uint decoder in
      let clock_end = clock + Decoder.read_var_uint decoder in
      if state < clock_end then raise Pending_structs;
      let index = ref (Store.find_index structs clock) in
      (* split the first item if necessary *)
      let first = Vec.get structs !index in
      if (not (is_deleted first)) && first.id.clock < clock then begin
        Vec.insert structs (!index + 1) (Store.split_item transaction first (clock - first.id.clock));
        incr index
      end;
      while !index < Vec.length structs && (Vec.get structs !index).id.clock < clock_end do
        let struct_ = Vec.get structs !index in
        incr index;
        if not (is_deleted struct_) then begin
          if clock_end < struct_.id.clock + struct_.length then
            Vec.insert structs !index (Store.split_item transaction struct_ (clock_end - struct_.id.clock));
          Item.delete struct_ transaction
        end
      done
    done
  done

let apply_update doc update origin =
  let decoder = Decoder.create update in
  Transaction.transact doc (Some origin) false (fun [@u] transaction ->
      transaction.local <- false;
      let client_refs = read_clients_struct_refs decoder doc in
      integrate_structs transaction doc.store client_refs;
      read_and_apply_delete_set decoder transaction doc.store)

let decode_state_vector bytes =
  let decoder = Decoder.create bytes in
  let sv = Table.create () in
  for _ = 1 to Decoder.read_var_uint decoder do
    let client = Decoder.read_var_uint decoder in
    Table.set sv client (Decoder.read_var_uint decoder)
  done;
  sv

(* The structs that a peer with the state vector [target] does not have, and all deletions. *)
let encode_state_as_update_to doc target =
  let known = decode_state_vector target in
  let encoder = Encoder.create () in
  Transaction.write_clients_structs encoder doc.store known;
  Delete_set.write encoder (Delete_set.of_store doc.store);
  Encoder.to_bytes encoder

let encode_state_as_update doc = encode_state_as_update_to doc (Bytes_js.of_array [| 0 |])

let encode_state_vector doc =
  let sv = Store.state_vector doc.store in
  let encoder = Encoder.create () in
  Encoder.write_var_uint encoder (Table.size sv);
  let entries = Table.by_client sv in
  for i = 0 to Vec.length entries - 1 do
    let client, clock = Vec.get entries i in
    Encoder.write_var_uint encoder client;
    Encoder.write_var_uint encoder clock
  done;
  Encoder.to_bytes encoder
