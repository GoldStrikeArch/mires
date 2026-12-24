(* Columns, rows and [row.getValue], with the aggregation functions that a group row's values need.
   These functions call each other: the aggregate of a group may read the aggregates of its
   groups. *)

type sort_fn = Text | Alphanumeric | Basic
type filter_fn = Includes_string | Starts_with | Equals_string | In_number_range
type aggregation_fn = Sum | Mean | Median | Max | Count | Unique_count | First

(* A column definition. [index] is its slot in the data rows and in the caches. *)
type column = {
  index : int;
  id : string;
  sort_fn : sort_fn;
  sort_undefined : int;
      (** The order of an undefined value against a defined one, 0 to leave it to [sort_fn]. *)
  invert_sorting : bool;
  filter_fn : filter_fn;
  aggregation_fn : aggregation_fn;
  enable_global_filter : bool;
}

type filter_mark = Untested | Passed | Failed

type t = {
  id : string;
  index : int;
  original : Cell.t array;
  mutable depth : int;
  mutable parent_id : string option;
  mutable sub_rows : t Vec.t;
  values_cache : Cell.t array;
  unique_values_cache : Cell.t array option array;
  grouping_values_cache : Cell.t array;
  mutable column_filters : filter_mark array;
      (** One mark per column, and that of the global filter in the last slot. *)
  mutable column_filters_meta : Cell.t array;
  mutable group : group option;
}

(* What makes a row a group. A sorted clone of the row shares it. *)
and group = {
  grouping_column : column;
  grouping_value : string;
  leaf_rows : t Vec.t;
  grouping : column array;
  grouping_depth : int;
  grouped_rows : t Vec.t;  (** The rows of the group before the next level of grouping. *)
  grouped_sub_rows : t Vec.t;  (** The sub-rows as grouped, not as sorted. *)
  grouped_values_cache : Cell.t array;
  mutable aggregation_values_cache : Cell.t array option;
}

let filter_slots column_count = Array.make (column_count + 1) Untested

let make ~column_count ~id ~original ~index ~depth ~parent_id =
  {
    id;
    index;
    original;
    depth;
    parent_id;
    sub_rows = Vec.create ();
    values_cache = Cell.slots column_count;
    unique_values_cache = Array.make column_count None;
    grouping_values_cache = Cell.slots column_count;
    column_filters = filter_slots column_count;
    column_filters_meta = Cell.slots column_count;
    group = None;
  }

(* The bounded quickselect. *)
let median values =
  let length = Vec.length values in
  let mid = length / 2 in
  let is_odd = length land 1 = 1 in
  let left = ref 0 and right = ref (length - 1) in
  let budget = ref (if Vec.exists values Float.is_nan then 0 else length * 8) in
  let sorted = ref false and searching = ref true in
  while !searching && !left < !right do
    budget := !budget - (!right - !left + 1);
    if !budget < 0 then begin
      Vec.sort values Float.compare;
      sorted := true;
      searching := false
    end
    else begin
      let pivot : float = Vec.get values ((!left + !right) / 2) in
      let i = ref !left and j = ref !right in
      while !i <= !j do
        while Vec.get values !i < pivot do
          incr i
        done;
        while Vec.get values !j > pivot do
          decr j
        done;
        if !i <= !j then begin
          let temp = Vec.get values !i in
          Vec.set values !i (Vec.get values !j);
          Vec.set values !j temp;
          incr i;
          decr j
        end
      done;
      if mid <= !j then right := !j else if mid >= !i then left := !i else searching := false
    end
  done;
  if is_odd then Vec.get values mid
  else if !sorted then (Vec.get values (mid - 1) +. Vec.get values mid) /. 2.
  else begin
    let lower = ref (Vec.get values 0) in
    for i = 1 to mid - 1 do
      let value = Vec.get values i in
      if value > !lower then lower := value
    done;
    (!lower +. Vec.get values mid) /. 2.
  end

(* The larger of a running maximum and a value; only numbers count. *)
let larger (max : Cell.t) (value : Cell.t) =
  match value with
  | Number number -> (
      match max with
      | Number high -> if number > high then value else max
      | Text _ | Undefined | Unset -> value)
  | Text _ | Undefined | Unset -> max

let sum_results results : Cell.t =
  let sum = ref 0. in
  for i = 0 to Vec.length results - 1 do
    match (Vec.get results i : Cell.t) with
    | Number number -> sum := !sum +. number
    | Text _ | Undefined | Unset -> ()
  done;
  Number !sum

(* Whether the sub-rows are groups by another column, whose own results can be merged. *)
let can_merge sub_rows (column : column) =
  let count = Vec.length sub_rows in
  let rec all_from i =
    i = count
    ||
    match (Vec.get sub_rows i).group with
    | Some { grouping_column; _ } -> grouping_column.index <> column.index && all_from (i + 1)
    | None -> false
  in
  count > 0 && all_from 0

let grouping_index (grouping : column array) (column : column) =
  let count = Array.length grouping in
  let rec find i =
    if i = count then -1
    else if (Array.unsafe_get grouping i).index = column.index then i
    else find (i + 1)
  in
  find 0

let rec get_value row (column : column) =
  match row.group with
  | None -> (
      match Array.unsafe_get row.values_cache column.index with
      | Unset ->
          let value = Array.unsafe_get row.original column.index in
          Array.unsafe_set row.values_cache column.index value;
          value
      | value -> value)
  | Some group -> get_group_value group column

and get_group_value group column =
  let index = grouping_index group.grouping column in
  if index <> -1 && index <= group.grouping_depth then
    let cache = group.grouped_values_cache in
    match Array.unsafe_get cache column.index with
    | Unset ->
        let value = get_value (Vec.get group.grouped_rows 0) column in
        Array.unsafe_set cache column.index value;
        value
    | value -> value
  else
    let cache =
      match group.aggregation_values_cache with
      | Some cache -> cache
      | None ->
          let cache = Cell.slots (Array.length group.grouped_values_cache) in
          group.aggregation_values_cache <- Some cache;
          cache
    in
    match Array.unsafe_get cache column.index with
    | Unset ->
        let value = aggregate_column_value group column in
        Array.unsafe_set cache column.index value;
        value
    | value -> value

and aggregate_column_value { grouped_rows = rows; grouped_sub_rows = sub_rows; _ } column : Cell.t =
  match column.aggregation_fn with
  | Sum -> if can_merge sub_rows column then merge_sum sub_rows column else sum rows column
  | Mean -> mean rows column
  | Median -> median_of_rows rows column
  | Max ->
      if can_merge sub_rows column then begin
        let results = sub_row_results sub_rows column in
        let max = ref Cell.Undefined in
        for i = 0 to Vec.length results - 1 do
          max := larger !max (Vec.get results i)
        done;
        !max
      end
      else max rows column
  | Count ->
      if can_merge sub_rows column then merge_sum sub_rows column
      else Number (float_of_int (Vec.length rows))
  | Unique_count -> unique_count rows column
  | First ->
      if can_merge sub_rows column then Vec.get (sub_row_results sub_rows column) 0
      else if Vec.length rows > 0 then get_value (Vec.get rows 0) column
      else Undefined

and sub_row_results sub_rows column =
  let results = Vec.create () in
  for i = 0 to Vec.length sub_rows - 1 do
    Vec.push results (get_value (Vec.get sub_rows i) column)
  done;
  results

and merge_sum sub_rows column = sum_results (sub_row_results sub_rows column)

and sum rows column =
  let sum = ref 0. in
  for i = 0 to Vec.length rows - 1 do
    match get_value (Vec.get rows i) column with
    | Number number -> sum := !sum +. number
    | Text _ | Undefined | Unset -> ()
  done;
  Number !sum

and mean rows column =
  let count = ref 0 and sum = ref 0. in
  for i = 0 to Vec.length rows - 1 do
    match get_value (Vec.get rows i) column with
    | Undefined | Unset -> ()
    | value ->
        let number = Cell.to_number value in
        if not (Float.is_nan number) then begin
          incr count;
          sum := !sum +. number
        end
  done;
  if !count > 0 then Number (!sum /. float_of_int !count) else Undefined

and median_of_rows rows column =
  let values = Vec.create () in
  for i = 0 to Vec.length rows - 1 do
    match get_value (Vec.get rows i) column with
    | Number number -> Vec.push values number
    | Text _ | Undefined | Unset -> ()
  done;
  if Vec.length values > 0 then Number (median values) else Undefined

and max rows column =
  let max = ref Cell.Undefined in
  for i = 0 to Vec.length rows - 1 do
    max := larger !max (get_value (Vec.get rows i) column)
  done;
  !max

and unique_count rows column =
  let values = Cell_set.create () in
  for i = 0 to Vec.length rows - 1 do
    Cell_set.add values (get_value (Vec.get rows i) column)
  done;
  Number (float_of_int (Cell_set.size values))
