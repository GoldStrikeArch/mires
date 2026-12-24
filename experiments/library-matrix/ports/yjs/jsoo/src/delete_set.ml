(* DeleteSet.js: the deleted clock ranges of each client. *)

open Model

(* Sorts the ranges of each client and joins those that touch. *)
let sort_and_merge (ds : delete_set) =
  Table.iter ds (fun _ dels ->
      Vec.sort dels (fun a b -> a.start - b.start);
      (* i is the current range, j the insert position *)
      let j = ref 1 in
      for i = 1 to Vec.length dels - 1 do
        let left = Vec.get dels (!j - 1) and right = Vec.get dels i in
        if left.start + left.len >= right.start then
          Vec.set dels (!j - 1)
            {
              start = left.start;
              len = Encoder.max_int left.len (right.start + right.len - left.start);
            }
        else begin
          if !j < i then Vec.set dels !j right;
          incr j
        end
      done;
      Vec.truncate dels !j)

let of_store (store : store) : delete_set =
  let ds = Table.create () in
  Table.iter store (fun client structs ->
      let items = Vec.create () in
      let count = Vec.length structs in
      let i = ref 0 in
      while !i < count do
        let struct_ = Vec.get structs !i in
        if is_deleted struct_ then begin
          let len = ref struct_.length in
          while !i + 1 < count && is_deleted (Vec.get structs (!i + 1)) do
            incr i;
            len := !len + (Vec.get structs !i).length
          done;
          Vec.push items { start = struct_.id.clock; len = !len }
        end;
        incr i
      done;
      if Vec.length items > 0 then Table.Client.set ds client items);
  ds

let write encoder (ds : delete_set) =
  Encoder.write_var_uint encoder (Table.size ds);
  let clients = Table.clients_descending ds in
  for i = 0 to Vec.length clients - 1 do
    let client = Vec.get clients i in
    let items =
      match Table.Client.find ds client with
      | Entry e -> e.value
      | Absent -> raise Value.Unexpected_case
    in
    Encoder.write_var_uint encoder client;
    let length = Vec.length items in
    Encoder.write_var_uint encoder length;
    for i = 0 to length - 1 do
      let item = Vec.get items i in
      Encoder.write_var_uint encoder item.start;
      Encoder.write_var_uint encoder item.len
    done
  done
