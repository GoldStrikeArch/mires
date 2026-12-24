(* The seeded program of libraries/rbush/reference.mjs. [Host] reads the input and builds the
   result. *)

open Rbush

let mix hash value = (hash * 31) + value

let mix_ids hash items =
  let hash = ref hash in
  for i = 0 to Vec.length items - 1 do
    hash := mix !hash (Vec.get items i).data
  done;
  !hash

let run input =
  let random = Random.make (Host.seed input) in
  let world = Host.world input and salt = Host.salt input in
  let item_size = Host.size input and query = Host.query input and detail = Host.detail input in
  let id = ref 0 in
  let box size : item =
    let min_x = (Random.next random *. world) +. salt in
    let min_y = (Random.next random *. world) +. salt in
    let max_x = min_x +. (Random.next random *. size) in
    let max_y = min_y +. (Random.next random *. size) in
    let data = !id in
    incr id;
    { min_x; min_y; max_x; max_y; data }
  in
  let tree = Rbush.make (Host.max_entries input) in
  let live = Vec.create () in
  let output = Host.output () in

  Array.iter
    (fun count ->
      let items = Vec.create () in
      for _ = 1 to count do
        Vec.push items (box item_size)
      done;
      for i = 0 to count - 1 do
        Vec.push live (Vec.get items i)
      done;
      Rbush.load tree items)
    (Host.loads input);

  let hits = ref 0 and hash = ref 0 and collisions = ref 0 in
  for _ = 1 to Host.rounds input do
    for _ = 1 to Host.inserts input do
      let item = box item_size in
      Vec.push live item;
      Rbush.insert tree item
    done;
    let removed = ref 0 in
    while !removed < Host.removes input && not (Vec.is_empty live) do
      let index = Quickselect.floor_int (Random.next random *. float_of_int (Vec.length live)) in
      let item = Vec.get live index in
      Vec.set live index (Vec.last live);
      ignore (Vec.pop live);
      Rbush.remove tree item;
      incr removed
    done;
    for _ = 1 to Host.searches input do
      let found = Rbush.search tree (box query) in
      hits := !hits + Vec.length found;
      hash := mix_ids !hash found
    done;
    for _ = 1 to Host.collides input do
      if Rbush.collides tree (box query) then incr collisions
    done;
    if detail then Host.emit output [| Host.int !hits; Host.int !hash; Host.int !collisions |]
  done;

  let all = Rbush.all tree in
  let order = mix_ids 0 all in
  let root = tree.root in
  Host.emit output
    [|
      Host.int !hits;
      Host.int !hash;
      Host.int !collisions;
      Host.int (Vec.length all);
      Host.int order;
      Host.int (height root);
      Host.float root.min_x;
      Host.float root.min_y;
      Host.float root.max_x;
      Host.float root.max_y;
    |];
  if detail then begin
    let rec visit node =
      let leaf = match node.data with Leaf _ -> true | Branch _ -> false in
      Host.emit output
        [|
          Host.int (height node);
          Host.bool leaf;
          Host.int (child_count node);
          Host.float node.min_x;
          Host.float node.min_y;
          Host.float node.max_x;
          Host.float node.max_y;
        |];
      match node.data with
      | Branch { children; _ } ->
        for i = 0 to Vec.length children - 1 do
          visit (Vec.get children i)
        done
      | Leaf _ -> ()
    in
    visit root
  end;
  output
