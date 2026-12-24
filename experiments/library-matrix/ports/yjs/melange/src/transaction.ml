(* Transaction.js and the parts of Doc.js that run transactions: every change of a document happens
   in one. When the outermost ends, deleted contents are dropped, structs are merged and the change
   is encoded for the [update] listeners. *)

open Model

let on doc name (listener : listener) =
  Idset.add (Table.find_or_add doc.listeners name (fun [@u] () -> Idset.create ())) listener

let emit doc name update origin =
  match Table.find doc.listeners name with
  | Some listeners ->
      let listeners = Idset.to_vec listeners in
      for i = 0 to Vec.length listeners - 1 do
        (Vec.get listeners i) update origin [@u]
      done
  | None -> ()

(* Records the event under the type and all its parents. *)
let rec call_type_observers shared transaction event =
  Vec.push (Table.find_or_add transaction.changed_parent_types shared (fun [@u] () -> Vec.create ())) event;
  match shared.item with
  | Some { parent = Some parent; _ } -> call_type_observers parent transaction event
  | _ -> ()

let call_observer shared transaction subs =
  (* the markers are not kept up to date with remote changes *)
  (match shared.markers with
  | Some markers when not transaction.local -> Vec.set_length markers 0
  | _ -> ());
  let event =
    match shared.kind with
    | Text ->
        let keys_changed = Idset.create () and child_list_changed = ref false in
        Idset.iter subs (fun sub ->
            if sub == None then child_list_changed := true else Idset.add keys_changed sub);
        { target = shared; within = transaction; child_list_changed = !child_list_changed; keys_changed }
    | Map _ | List _ ->
        { target = shared; within = transaction; child_list_changed = false; keys_changed = subs }
  in
  call_type_observers shared transaction event

(* Writes the structs of [store] that a peer with the state [known] does not have. *)
let write_clients_structs encoder (store : store) known =
  let sm = Table.create () in
  Table.iter known (fun clock client ->
      if Store.get_state store client > clock then Table.set sm client clock);
  Table.iter (Store.state_vector store) (fun _ client ->
      if not (Table.mem known client) then Table.set sm client 0);
  Encoder.write_var_uint encoder (Table.size sm);
  (* Higher client ids first: this heavily improves the conflict algorithm. *)
  let entries = Table.by_client sm in
  for i = 0 to Vec.length entries - 1 do
    let client, clock = Vec.get entries i in
    let structs = Store.structs_of store client in
    (* make sure the first id exists *)
    let clock = Encoder.max_int clock (Vec.get structs 0).id.clock in
    let start = Store.find_index structs clock in
    let count = Vec.length structs in
    Encoder.write_var_uint encoder (count - start);
    Encoder.write_var_uint encoder client;
    Encoder.write_var_uint encoder clock;
    let first = Vec.get structs start in
    Item.write first encoder (clock - first.id.clock);
    for i = start + 1 to count - 1 do
      Item.write (Vec.get structs i) encoder 0
    done
  done

let has_new_state transaction =
  Table.find_entry transaction.after_state (fun [@u] client clock ->
      match Table.find transaction.before_state client with
      | Some before -> before <> clock
      | None -> true)
  != None

(* Returns false when the transaction changed nothing. *)
let write_update_message encoder transaction =
  if Table.size transaction.delete_set = 0 && not (has_new_state transaction) then false
  else begin
    Delete_set.sort_and_merge transaction.delete_set;
    write_clients_structs encoder transaction.in_doc.store transaction.before_state;
    Delete_set.write encoder transaction.delete_set;
    true
  end

(* Merges the struct at [pos] with those to its left. Returns how many were merged. *)
let try_to_merge_with_lefts structs pos =
  let right = ref (Vec.get structs pos) and i = ref pos and merging = ref true in
  while !merging && !i > 0 do
    let current = !right and left = Vec.get structs (!i - 1) in
    if is_deleted left = is_deleted current && Item.merge_with left current then begin
      (match (current.parent_sub, current.parent) with
      | Some key, Some parent when Item.points_to (Table.find parent.map key) current ->
          Table.set parent.map key left
      | _ -> ());
      right := left;
      decr i
    end
    else merging := false
  done;
  let merged = pos - !i in
  if merged > 0 then Vec.remove structs (pos + 1 - merged) merged;
  merged

let try_gc_delete_set (ds : delete_set) store =
  Table.iter ds (fun delete_items client ->
      let structs = Store.structs_of store client in
      for di = Vec.length delete_items - 1 downto 0 do
        let { start; len } = Vec.get delete_items di in
        let stop = start + len in
        let si = ref (Store.find_index structs start) in
        while !si < Vec.length structs && (Vec.get structs !si).id.clock < stop do
          let struct_ = Vec.get structs !si in
          if (not (is_collected struct_)) && is_deleted struct_ && not (is_kept struct_) then
            Item.gc struct_ store false;
          incr si
        done
      done)

let try_merge_delete_set (ds : delete_set) store =
  (* from right to left for better efficiency and so that no merge target is missed *)
  Table.iter ds (fun delete_items client ->
      let structs = Store.structs_of store client in
      for di = Vec.length delete_items - 1 downto 0 do
        let { start; len } = Vec.get delete_items di in
        (* start with merging the item next to the last deleted item *)
        let next = 1 + Store.find_index structs (start + len - 1) in
        let si = ref (Encoder.min_int (Vec.length structs - 1) next) in
        while !si > 0 && (Vec.get structs !si).id.clock >= start do
          si := !si - 1 - try_to_merge_with_lefts structs !si
        done
      done)

let rec cleanup_transactions cleanups i =
  if i < Vec.length cleanups then begin
    let transaction = Vec.get cleanups i in
    let doc = transaction.in_doc and ds = transaction.delete_set in
    let store = doc.store and merge_structs = transaction.merge_structs in
    Delete_set.sort_and_merge ds;
    transaction.after_state <- Store.state_vector store;
    emit doc "beforeObserverCalls" None None;
    Table.iter transaction.changed (fun subs shared ->
        match shared.item with
        | Some item when is_deleted item -> ()
        | _ -> call_observer shared transaction subs);
    emit doc "afterTransaction" None None;
    (* Replace deleted items with [Deleted] contents or collected structs.
       This is where content is actually removed from the document. *)
    try_gc_delete_set ds store;
    try_merge_delete_set ds store;
    (* on all affected clients, try to merge *)
    Table.iter transaction.after_state (fun clock client ->
        let before_clock = state_before transaction client in
        if before_clock <> clock then begin
          let structs = Store.structs_of store client in
          (* from right to left so that entries can be removed *)
          let first_change_pos = Encoder.max_int (Store.find_index structs before_clock) 1 in
          let i = ref (Vec.length structs - 1) in
          while !i >= first_change_pos do
            i := !i - 1 - try_to_merge_with_lefts structs !i
          done
        end);
    (* try to merge what was split *)
    for i = Vec.length merge_structs - 1 downto 0 do
      let { client; clock } = (Vec.get merge_structs i).id in
      let structs = Store.structs_of store client in
      let pos = Store.find_index structs clock in
      let both_merged = pos + 1 < Vec.length structs && try_to_merge_with_lefts structs (pos + 1) > 1 in
      if (not both_merged) && pos > 0 then ignore (try_to_merge_with_lefts structs pos)
    done;
    if
      (not transaction.local)
      && Store.get_state store doc.client_id <> state_before transaction doc.client_id
    then
      (* Upstream picks a new random client id when another peer uses this one. *)
      raise Value.Unexpected_case;
    emit doc "afterTransactionCleanup" None None;
    if Table.mem doc.listeners "update" then begin
      let encoder = Encoder.create () in
      if write_update_message encoder transaction then
        emit doc "update" (Some (Encoder.to_bytes encoder)) transaction.from
    end;
    if Vec.length cleanups <= i + 1 then begin
      doc.transaction_cleanups <- Vec.create ();
      emit doc "afterAllTransactions" None None
    end
    else cleanup_transactions cleanups (i + 1)
  end

(* Runs [f] in the current transaction, or in a new one that ends with it. *)
let transact doc origin local (f : (transaction -> unit)[@u]) =
  match doc.transaction with
  | Some transaction -> f transaction [@u]
  | None ->
      let cleanups = doc.transaction_cleanups in
      let transaction =
        {
          in_doc = doc;
          delete_set = Delete_set.create ();
          before_state = Store.state_vector doc.store;
          after_state = Table.create ();
          changed = Table.create ();
          changed_parent_types = Table.create ();
          merge_structs = Vec.create ();
          from = origin;
          local;
        }
      in
      doc.transaction <- Some transaction;
      Vec.push cleanups transaction;
      if Vec.length cleanups = 1 then emit doc "beforeAllTransactions" None None;
      emit doc "beforeTransaction" None None;
      f transaction [@u];
      let finish_cleanup = transaction == Vec.get cleanups 0 in
      doc.transaction <- None;
      (* A listener may start new transactions; the loop cleans them up one after another. *)
      if finish_cleanup then cleanup_transactions cleanups 0
