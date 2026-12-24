(* The seeded program of libraries/tanstack-table/reference.mjs. [Host] reads the input and builds
   the result. *)

(* [(Math.imul(hash, 31) + value) | 0] *)
let mix hash value = (hash * 31) + value

let mix_string hash text =
  let hash = ref hash in
  for i = 0 to String.length text - 1 do
    hash := mix !hash (Text.code_at text i)
  done;
  !hash

(* [mix] of a value that may have a fraction: the sum is truncated and wraps to 32 bits. *)
let mix_number hash value =
  let sum = Float.trunc (float_of_int (hash * 31) +. value) in
  let wrapped = sum -. (4294967296. *. Float.floor (sum /. 4294967296.)) in
  int_of_float (if wrapped >= 2147483648. then wrapped -. 4294967296. else wrapped)

let mulberry32 seed =
  let state = ref seed in
  fun () ->
    state := !state + 0x6d2b79f5;
    let t = (!state lxor (!state lsr 15)) * (1 lor !state) in
    let t = (t + ((t lxor (t lsr 7)) * (61 lor t))) lxor t in
    let t = t lxor (t lsr 14) in
    (* [t >>> 0] as a float *)
    let unsigned = if t < 0 then float_of_int t +. 4294967296. else float_of_int t in
    unsigned /. 4294967296.

(* A random integer below [n]. *)
let below next n = int_of_float (next () *. float_of_int n)
let pick next items = items.(below next (Array.length items))
let char_at text index = String.make 1 text.[index]

let first_names =
  [|
    "Ada"; "Alan"; "Barbara"; "Claude"; "Dennis"; "Donald"; "Edsger"; "Frances"; "Grace"; "Guido";
    "Hedy"; "Jean"; "John"; "Karen"; "Katherine"; "Ken"; "Leslie"; "Linus"; "Margaret"; "Niklaus";
    "Radia"; "Robin"; "Shafi"; "Tony";
  |]

let last_names =
  [|
    "Allen"; "Backus"; "Dijkstra"; "Goldwasser"; "Hamilton"; "Hoare"; "Hopper"; "Johnson";
    "Kernighan"; "Knuth"; "Lamarr"; "Lamport"; "Liskov"; "Lovelace"; "Milner"; "Perlman"; "Ritchie";
    "Shannon"; "Thompson"; "Torvalds"; "Turing"; "Wirth";
  |]

let statuses = [| "relationship"; "complicated"; "single" |]
let regions = [| "north"; "south"; "east"; "west"; "central"; "coast"; "island" |]
let searches = [| "an"; "er"; "th"; "on"; "li"; "gr"; "zz"; "a1"; "7" |]

(* One value per column, in the order of [columns]. *)
let make_person next : Cell.t array =
  let below = below next in
  let first_name = pick next first_names in
  let last_name = pick next last_names in
  let letter = char_at "abcdefgh" (below 8) in
  let number = string_of_int (below 400) in
  let code = letter ^ number ^ "-" ^ string_of_int (below 30) in
  let age : Cell.t = if below 40 = 0 then Undefined else Number (float_of_int (18 + below 60)) in
  let visits = float_of_int (below 1000) in
  let progress = float_of_int (below 10000) /. 100. in
  let status = pick next statuses in
  let region = pick next regions in
  [|
    Text first_name; Text last_name; Text code; age; Number visits; Number progress; Text status;
    Text region;
  |]

let columns : Row.column array =
  let column index id sort_fn filter_fn aggregation_fn enable_global_filter : Row.column =
    {
      index;
      id;
      sort_fn;
      sort_undefined = 1;
      invert_sorting = false;
      filter_fn;
      aggregation_fn;
      enable_global_filter;
    }
  in
  [|
    column 0 "firstName" Text Includes_string Unique_count true;
    column 1 "lastName" Text Includes_string Count true;
    column 2 "code" Alphanumeric Starts_with First true;
    column 3 "age" Basic In_number_range Mean false;
    column 4 "visits" Basic In_number_range Sum false;
    column 5 "progress" Basic In_number_range Median false;
    column 6 "status" Text Equals_string Count true;
    column 7 "region" Text Equals_string Max true;
  |]

let groupings =
  [| [| "status" |]; [| "region" |]; [| "region"; "status" |]; [| "status"; "region"; "firstName" |] |]

let filter_value next id : Filter_fns.value =
  match id with
  | "firstName" -> Search (String.sub (pick next first_names) 0 2)
  | "lastName" -> Search (String.sub (pick next last_names) 1 2)
  | "code" ->
      let letter = char_at "ABCDEFGH" (below next 8) in
      Search (letter ^ string_of_int (1 + below next 9))
  | "age" ->
      let low = 18 + below next 40 in
      Range { min = float_of_int low; max = float_of_int (low + 5 + below next 30) }
  | "visits" ->
      let low = below next 700 in
      Range { min = float_of_int (low + 300); max = float_of_int low }
  | "progress" ->
      let low = float_of_int (below next 60) in
      Range { min = low +. 0.5; max = low +. 40.25 }
  | "status" -> Search (pick next statuses)
  | _ -> Search (pick next regions)

let random_column_id next = (pick next columns).id

let act table next page_size op =
  (* Every change but paging returns to the first page, as a grid does. *)
  if op <> "page" then Table.set_pagination table { page_index = 0; page_size };
  match op with
  | "sort" ->
      let id = random_column_id next in
      Table.set_sorting table [| { id; desc = below next 2 = 1 } |]
  | "multisort" ->
      let first = below next 8 in
      let first_desc = below next 2 = 1 in
      let second = (first + 1 + below next 7) mod 8 in
      let second_desc = below next 2 = 1 in
      Table.set_sorting table
        [| { id = columns.(first).id; desc = first_desc };
           { id = columns.(second).id; desc = second_desc } |]
  | "unsort" -> Table.set_sorting table [||]
  | "filter" ->
      let id = random_column_id next in
      let value = filter_value next id in
      Table.set_column_filters table (fun _ -> [ { id; value } ])
  | "narrow" ->
      let id = random_column_id next in
      let value = filter_value next id in
      Table.set_column_filters table (fun old ->
          let is_other (filter : Row_models.column_filter) = not (String.equal filter.id id) in
          List.filter is_other old @ [ { id; value } ])
  | "unfilter" -> Table.set_column_filters table (fun _ -> [])
  | "search" -> Table.set_global_filter table (Some (pick next searches))
  | "unsearch" -> Table.set_global_filter table None
  | "group" -> Table.set_grouping table (pick next groupings)
  | "ungroup" -> Table.set_grouping table [||]
  | "expand" -> Table.set_expanded table All
  | "open" ->
      let expanded = String_map.create () in
      let first_rows = Vec.slice (Table.get_sorted_row_model table).rows 0 5 in
      Vec.iter first_rows (fun (row : Row.t) -> String_map.set expanded row.id true);
      Table.set_expanded table (Rows expanded)
  | "collapse" -> Table.set_expanded table (Rows (String_map.create ()))
  | "page" ->
      let row_count = Vec.length (Table.get_pre_paginated_row_model table).rows in
      let pages = (row_count + page_size - 1) / page_size in
      Table.set_pagination table { page_index = below next (Int.max pages 1); page_size }
  | _ -> ()

let cell_result : Cell.t -> Host.json = function
  | Text text -> Host.string text
  | Number number -> Host.float number
  | Undefined | Unset -> Host.null

(* Reads every cell of the visible page, and returns the new hash and the report on the step. *)
let render table previous_hash detail op =
  let model = Table.get_row_model table in
  let cells = Vec.create () in
  let hash = ref previous_hash in
  Vec.iter model.rows (fun (row : Row.t) ->
      hash := mix (mix_string !hash row.id) row.depth;
      let line = Vec.create () in
      if detail then begin
        Vec.push line (Host.string row.id);
        Vec.push line (Host.int row.depth);
        Vec.push line (Host.int (Vec.length row.sub_rows))
      end;
      for i = 0 to Array.length columns - 1 do
        let value = Row.get_value row columns.(i) in
        (match value with
        | Text text -> hash := mix_string !hash text
        | Number number -> hash := mix_number !hash number
        | Undefined | Unset -> ());
        if detail then Vec.push line (cell_result value)
      done;
      if detail then Vec.push cells (Host.array line));
  let step = Vec.create () in
  Vec.push step (Host.string op);
  Vec.push step (Host.int (Vec.length (Table.get_filtered_row_model table).flat_rows));
  Vec.push step (Host.int (Vec.length (Table.get_grouped_row_model table).rows));
  Vec.push step (Host.int (Vec.length (Table.get_pre_paginated_row_model table).rows));
  Vec.push step (Host.int (Vec.length model.rows));
  Vec.push step (Host.int (Vec.length model.flat_rows));
  Vec.push step (Host.int !hash);
  if detail then Vec.push step (Host.array cells);
  (!hash, Host.array step)

let run input =
  let seed = Host.seed input and page_size = Host.page_size input in
  let detail = Host.detail input and script = Host.script input in
  let next_person = mulberry32 (seed + Host.salt input) in
  let data = Array.init (Host.rows input) (fun _ -> make_person next_person) in
  let next = mulberry32 seed in
  let table = Table.make ~data ~columns ~pagination:{ page_index = 0; page_size } in
  let out = Vec.create () in
  let hash = ref 0 in
  let render op =
    let next_hash, step = render table !hash detail op in
    hash := next_hash;
    Vec.push out step
  in
  render "mount";
  for _ = 1 to Host.repeat input do
    Array.iter
      (fun op ->
        act table next page_size op;
        render op)
      script
  done;
  Host.array out
