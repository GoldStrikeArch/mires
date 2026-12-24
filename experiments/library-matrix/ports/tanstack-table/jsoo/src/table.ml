(* The table: its state slices and the memoised pipeline of row models. A slice or a model is "the
   same" when it is the same object. *)

open Row_models

(* The last result of a function and the inputs it came from. *)
type ('a, 'b, 'c, 'result) memo = { mutable last : ('a * 'b * 'c * 'result) option }

let memo () = { last = None }

let memoise memo a b c compute =
  match memo.last with
  | Some (last_a, last_b, last_c, result) when last_a == a && last_b == b && last_c == c -> result
  | _ ->
      let result = compute () in
      memo.last <- Some (a, b, c, result);
      result

type data = Cell.t array array
type columns = Row.column array

type t = {
  data : data;
  columns : columns;
  columns_by_id : Row.column String_map.t;
  (* State *)
  mutable sorting : column_sort array;
  mutable column_filters : column_filter array;
  mutable global_filter : string option;
  mutable grouping : string array;
  mutable expanded : expanded;
  mutable pagination : pagination;
  (* Memos *)
  leaf_columns : (string array, unit, unit, columns) memo;
  leaf_columns_by_id : (columns, unit, unit, Row.column String_map.t) memo;
  core_row_model : (data, unit, unit, Row_models.t) memo;
  filtered_row_model : (Row_models.t, column_filter array, string option, Row_models.t) memo;
  grouped_row_model : (string array, Row_models.t, unit, Row_models.t) memo;
  sorted_row_model : (column_sort array, Row_models.t, unit, Row_models.t) memo;
  expanded_row_model : (expanded, Row_models.t, unit, Row_models.t) memo;
  paginated_row_model : (Row_models.t, pagination, unit, Row_models.t) memo;
}

let by_id columns =
  let result = String_map.create () in
  Array.iter (fun (column : Row.column) -> String_map.set result column.id column) columns;
  result

let make ~data ~columns ~pagination =
  {
    data;
    columns;
    columns_by_id = by_id columns;
    sorting = [||];
    column_filters = [||];
    global_filter = None;
    grouping = [||];
    expanded = Rows (String_map.create ());
    pagination;
    leaf_columns = memo ();
    leaf_columns_by_id = memo ();
    core_row_model = memo ();
    filtered_row_model = memo ();
    grouped_row_model = memo ();
    sorted_row_model = memo ();
    expanded_row_model = memo ();
    paginated_row_model = memo ();
  }

let get_column table id = String_map.find_opt table.columns_by_id id

(* The leaf columns in display order: the grouped ones first. *)
let get_all_leaf_columns table =
  let { grouping; columns; _ } = table in
  memoise table.leaf_columns grouping () () (fun () ->
      if Array.length grouping = 0 then columns
      else
        let grouped = List.filter_map (get_column table) (Array.to_list grouping) in
        let is_grouped (column : Row.column) = Array.exists (String.equal column.id) grouping in
        let others = List.filter (fun column -> not (is_grouped column)) (Array.to_list columns) in
        Array.of_list (grouped @ others))

let get_all_leaf_columns_by_id table =
  let columns = get_all_leaf_columns table in
  memoise table.leaf_columns_by_id columns () () (fun () -> by_id columns)

(* Row models *)

let get_core_row_model table =
  memoise table.core_row_model table.data () () (fun () ->
      core (Array.length table.columns) table.data)

let get_filtered_row_model table =
  let row_model = get_core_row_model table in
  let { column_filters; global_filter; _ } = table in
  memoise table.filtered_row_model row_model column_filters global_filter (fun () ->
      filtered row_model column_filters global_filter (get_all_leaf_columns table)
        (get_column table))

let get_grouped_row_model table =
  let grouping = table.grouping in
  let row_model = get_filtered_row_model table in
  memoise table.grouped_row_model grouping row_model () (fun () ->
      grouped grouping row_model (Array.length table.columns) (get_column table))

let get_sorted_row_model table =
  let sorting = table.sorting in
  let row_model = get_grouped_row_model table in
  memoise table.sorted_row_model sorting row_model () (fun () ->
      sorted sorting row_model (get_column table))

let get_expanded_row_model table =
  let expanded = table.expanded in
  let row_model = get_sorted_row_model table in
  memoise table.expanded_row_model expanded row_model () (fun () ->
      expanded_rows expanded row_model)

let get_pre_paginated_row_model = get_expanded_row_model

let get_row_model table =
  let row_model = get_pre_paginated_row_model table in
  let pagination = table.pagination in
  memoise table.paginated_row_model row_model pagination () (fun () ->
      paginated row_model pagination)

(* Setters: a slice that is equal to the current one leaves the current one in place. *)

let same_items a b same = a == b || (Array.length a = Array.length b && Array.for_all2 same a b)

let set_sorting table sorting =
  let same (a : column_sort) (b : column_sort) = String.equal a.id b.id && Bool.equal a.desc b.desc in
  if not (same_items table.sorting sorting same) then table.sorting <- sorting

let same_filter_value (a : Filter_fns.value) (b : Filter_fns.value) =
  match (a, b) with
  | Search a, Search b -> String.equal a b
  | Range a, Range b -> Float.equal a.min b.min && Float.equal a.max b.max
  | Search _, Range _ | Range _, Search _ -> false

let set_column_filters table updater =
  let columns_by_id = get_all_leaf_columns_by_id table in
  let is_kept { id; value } =
    match String_map.find_opt columns_by_id id with
    | Some _ -> not (Filter_fns.auto_remove value)
    | None -> true
  in
  let column_filters =
    Array.of_list (List.filter is_kept (updater (Array.to_list table.column_filters)))
  in
  let same a b = String.equal a.id b.id && same_filter_value a.value b.value in
  if not (same_items table.column_filters column_filters same) then
    table.column_filters <- column_filters

let set_global_filter table global_filter =
  if not (Option.equal String.equal table.global_filter global_filter) then
    table.global_filter <- global_filter

let set_grouping table grouping =
  if not (same_items table.grouping grouping String.equal) then table.grouping <- grouping

(* The expanded state is replaced without a comparison, as upstream. *)
let set_expanded table expanded = table.expanded <- expanded

let set_pagination table pagination =
  let { page_index; page_size } = table.pagination in
  if page_index <> pagination.page_index || page_size <> pagination.page_size then
    table.pagination <- pagination
