(* The table's state (libraries/preact/store.mjs). *)

type row = { id : int; label : string }
type table = { rows : row array; selected : int }

type action =
  | Create of int
  | Append of int
  | Update
  | Edit
  | Shuffle
  | Swap
  | Insert
  | Drop
  | Reverse
  | Clear
  | Remove of int
  | Select of int

let next = ref (Random.mulberry32 0)
let next_id = ref 1

let seed value first_id =
  next := Random.mulberry32 value;
  next_id := first_id

let random max = Random.below !next max

let adjectives =
  [|
    "pretty"; "large"; "big"; "small"; "tall"; "short"; "long"; "handsome"; "plain"; "quaint"; "clean";
    "elegant"; "easy"; "angry"; "crazy"; "helpful"; "mushy"; "odd"; "unsightly"; "adorable"; "important";
    "inexpensive"; "cheap"; "expensive"; "fancy"; {js|naïve|js};
  |] [@@ocamlformat "disable"]

let colours =
  [|
    "red"; "yellow"; "blue"; "green"; "pink"; "brown"; "purple"; "brown"; "white"; "black"; "orange";
    {js|紫色|js};
  |] [@@ocamlformat "disable"]

let nouns =
  [|
    "table"; "chair"; "house"; "bbq"; "desk"; "car"; "pony"; "cookie"; "sandwich"; "burger"; "pizza";
    "mouse"; "keyboard"; {js|🦊|js};
  |] [@@ocamlformat "disable"]

let pick words = words.(random (Array.length words))

let label () =
  let adjective = pick adjectives in
  let colour = pick colours in
  let noun = pick nouns in
  String.concat " " [ adjective; colour; noun ]

let create_row _ =
  let id = !next_id in
  incr next_id;
  { id; label = label () }

let create_rows count = Array.init count create_row

let swap_items items i j =
  let item = items.(i) in
  items.(i) <- items.(j);
  items.(j) <- item

let shuffled items =
  let out = Array.copy items in
  for i = Array.length out - 1 downto 1 do
    swap_items out i (random (i + 1))
  done;
  out

let sample items least =
  let out = shuffled items in
  Array.sub out 0 (least + random (Array.length items - least + 1))

let edit_tenth rows =
  let length = Array.length rows in
  let out = Array.copy rows in
  for _ = 1 to (length + 9) / 10 do
    let index = random length in
    out.(index) <- { (rows.(index)) with label = label () }
  done;
  out

let swapped rows =
  if Array.length rows < 2 then rows
  else
    let out = Array.copy rows in
    let i = random (Array.length rows) in
    let j = random (Array.length rows) in
    swap_items out i j;
    out

let inserted rows =
  let add out row = row :: (if random 10 = 0 then create_row () :: out else out) in
  let out = Array.fold_left add [] rows in
  Array.of_list (List.rev (create_row () :: out))

let reversed rows =
  let last = Array.length rows - 1 in
  Array.init (last + 1) (fun i -> rows.(last - i))

let filter keep rows = Array.of_seq (Seq.filter keep (Array.to_seq rows))
let update_tenth i row = if i mod 10 = 0 then { row with label = row.label ^ " !!!" } else row

let reduce ({ rows; selected } as table) = function
  | Create count -> { rows = create_rows count; selected = 0 }
  | Append count -> { table with rows = Array.append rows (create_rows count) }
  | Update -> { table with rows = Array.mapi update_tenth rows }
  | Edit -> { table with rows = edit_tenth rows }
  | Shuffle -> { table with rows = shuffled rows }
  | Swap -> { table with rows = swapped rows }
  | Insert -> { table with rows = inserted rows }
  | Drop -> { table with rows = filter (fun _ -> random 10 <> 0) rows }
  | Reverse -> { table with rows = reversed rows }
  | Clear -> { rows = [||]; selected = 0 }
  | Remove id -> { rows = filter (fun row -> row.id <> id) rows; selected }
  | Select id -> { rows; selected = id }
