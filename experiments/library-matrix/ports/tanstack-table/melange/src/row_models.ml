(* The row models. Each function computes one model from its inputs; Table memoises them. *)

type t = { rows : Row.t Vec.t; flat_rows : Row.t Vec.t; rows_by_id : Row.t String_map.t }
type column_sort = { id : string; desc : bool }
type column_filter = { id : string; value : Filter_fns.value }
type expanded = All | Rows of bool String_map.t
type pagination = { page_index : int; page_size : int }

let core column_count data =
  let rows = Vec.create () and flat_rows = Vec.create () in
  let rows_by_id = String_map.create () in
  for index = 0 to Array.length data - 1 do
    let original = Array.unsafe_get data index in
    let id = string_of_int index in
    let row = Row.make ~column_count ~id ~original ~index ~depth:0 ~parent_id:None in
    Vec.push flat_rows row;
    String_map.set rows_by_id id row;
    Vec.push rows row
  done;
  { rows; flat_rows; rows_by_id }

(* Filtering *)

type resolved_filter = { column : Row.column; filter_fn : Row.filter_fn; value : Filter_fns.value }

let max_leaf_row_filter_depth = 100

let rec add_sub_rows_to_flat_arrays sub_rows flat_rows rows_by_id =
  Vec.iter sub_rows (fun (row : Row.t) ->
      Vec.push flat_rows row;
      String_map.set rows_by_id row.id row;
      if not (Vec.is_empty row.sub_rows) then
        add_sub_rows_to_flat_arrays row.sub_rows flat_rows rows_by_id)

(* Whether no filter from slot [i] on has rejected the row. *)
let rec passes_from i filterable_slots (row : Row.t) =
  i = Vec.length filterable_slots
  ||
  match Array.unsafe_get row.column_filters (Vec.get filterable_slots i) with
  | Failed -> false
  | Passed | Untested -> passes_from (i + 1) filterable_slots row

let filter_row_model_from_root rows filterable_slots column_count =
  let flat_rows = Vec.create () and rows_by_id = String_map.create () in
  let rec recurse rows level =
    let filtered_rows = Vec.create () in
    for i = 0 to Vec.length rows - 1 do
      let row : Row.t = Vec.get rows i in
      if passes_from 0 filterable_slots row then
        if (not (Vec.is_empty row.sub_rows)) && level < max_leaf_row_filter_depth then begin
          let { Row.id; original; index; depth; parent_id; _ } = row in
          let new_row = Row.make ~column_count ~id ~original ~index ~depth ~parent_id in
          new_row.column_filters <- row.column_filters;
          new_row.column_filters_meta <- row.column_filters_meta;
          Vec.push filtered_rows new_row;
          Vec.push flat_rows new_row;
          String_map.set rows_by_id id new_row;
          new_row.sub_rows <- recurse row.sub_rows (level + 1)
        end
        else begin
          Vec.push filtered_rows row;
          Vec.push flat_rows row;
          String_map.set rows_by_id row.id row;
          if not (Vec.is_empty row.sub_rows) then
            add_sub_rows_to_flat_arrays row.sub_rows flat_rows rows_by_id
        end
    done;
    filtered_rows
  in
  let rows = recurse rows 0 in
  { rows; flat_rows; rows_by_id }

let reset_filters (row : Row.t) column_count =
  row.column_filters <- Row.filter_slots column_count;
  row.column_filters_meta <- Cell.slots column_count

let mark passes : Row.filter_mark = if passes then Passed else Failed

(* [leaf_columns] are the columns in display order, [get_column] finds a column by id. *)
let filtered row_model column_filters global_filter leaf_columns get_column =
  let column_count = Array.length leaf_columns in
  let global_filter = Option.value global_filter ~default:"" in
  let has_global_filter = global_filter <> "" in
  let { rows; flat_rows; _ } = row_model in
  if Vec.is_empty rows || (Array.length column_filters = 0 && not has_global_filter) then begin
    for i = 0 to Vec.length flat_rows - 1 do
      reset_filters (Vec.get flat_rows i) column_count
    done;
    row_model
  end
  else begin
    let resolved_column_filters = Vec.create () and filterable_slots = Vec.create () in
    Array.iter
      (fun { id; value } ->
        match get_column id with
        | Some (column : Row.column) ->
            let filter_fn = column.filter_fn in
            let value = Filter_fns.resolve_filter_value filter_fn value in
            Vec.push resolved_column_filters { column; filter_fn; value };
            Vec.push filterable_slots column.index
        | None -> ())
      column_filters;
    let resolved_global_filters = Vec.create () in
    let global_slot = column_count in
    if has_global_filter then
      Array.iter
        (fun (column : Row.column) ->
          if column.enable_global_filter then begin
            let filter_fn = Row.Includes_string in
            let value = Filter_fns.resolve_filter_value filter_fn (Search global_filter) in
            Vec.push resolved_global_filters { column; filter_fn; value }
          end)
        leaf_columns;
    let global_count = Vec.length resolved_global_filters in
    if global_count > 0 then Vec.push filterable_slots global_slot;

    for i = 0 to Vec.length flat_rows - 1 do
      let row = Vec.get flat_rows i in
      reset_filters row column_count;
      for j = 0 to Vec.length resolved_column_filters - 1 do
        let { column; filter_fn; value } = Vec.get resolved_column_filters j in
        Array.unsafe_set row.column_filters column.index
          (mark (Filter_fns.test filter_fn row column value))
      done;
      if global_count > 0 then begin
        let j = ref 0 and passes = ref false in
        while (not !passes) && !j < global_count do
          let { column; filter_fn; value } = Vec.get resolved_global_filters !j in
          passes := Filter_fns.test filter_fn row column value;
          incr j
        done;
        Array.unsafe_set row.column_filters global_slot (mark !passes)
      end
    done;

    filter_row_model_from_root rows filterable_slots column_count
  end

(* Grouping *)

type group_rows = {
  key : string;
  group_id : string;
  members : Row.t Vec.t;
  mutable has_sub_rows : bool;
}

let rec reset_row_relationships rows depth parent_id =
  for i = 0 to Vec.length rows - 1 do
    let row : Row.t = Vec.get rows i in
    row.depth <- depth;
    row.parent_id <- parent_id;
    if not (Vec.is_empty row.sub_rows) then
      reset_row_relationships row.sub_rows (depth + 1) (Some row.id)
  done

(* Appends the leaf rows below [rows]. *)
let rec collect_leaf_rows rows result =
  Vec.iter rows (fun (row : Row.t) ->
      if Vec.is_empty row.sub_rows then Vec.push result row
      else collect_leaf_rows row.sub_rows result)

let grouped grouping (row_model : t) column_count get_column =
  if Vec.is_empty row_model.rows || Array.length grouping = 0 then begin
    reset_row_relationships row_model.rows 0 None;
    row_model
  end
  else begin
    let existing_grouping = Array.of_list (List.filter_map get_column (Array.to_list grouping)) in
    let flat_rows = Vec.create () and rows_by_id = String_map.create () in
    (* Whether the rows of the first level are the source rows in order, ungrouped and complete. *)
    let indexed = ref true in

    let rec append_rows rows depth parent_id leaves =
      for i = 0 to Vec.length rows - 1 do
        let row : Row.t = Vec.get rows i in
        row.depth <- depth;
        if Option.is_some parent_id then row.parent_id <- parent_id;
        Vec.push flat_rows row;
        String_map.set rows_by_id row.id row;
        if not (Vec.is_empty row.sub_rows) then
          row.sub_rows <- append_rows row.sub_rows (depth + 1) None leaves
        else match leaves with Some leaves -> Vec.push leaves row | None -> ()
      done;
      Vec.copy rows
    in

    let rec group_up_recursively rows depth parent_id =
      if depth >= Array.length existing_grouping then append_rows rows depth None None
      else begin
        let column : Row.column = existing_grouping.(depth) in
        let groups = Vec.create () and groups_by_key = String_map.create () in
        for i = 0 to Vec.length rows - 1 do
          let row = Vec.get rows i in
          if depth = 0 && !indexed then begin
            let id = string_of_int i in
            match String_map.find_opt row_model.rows_by_id id with
            | Some source when source == row -> String_map.set rows_by_id id row
            | Some _ | None -> indexed := false
          end;
          let key = Cell.to_string (Row.get_value row column) in
          let group =
            match String_map.find_opt groups_by_key key with
            | Some group ->
                Vec.push group.members row;
                group
            | None ->
                let id = column.id ^ ":" ^ key in
                let id =
                  match parent_id with Some parent_id -> parent_id ^ ">" ^ id | None -> id
                in
                let group = { key; group_id = id; members = Vec.singleton row; has_sub_rows = false } in
                String_map.set groups_by_key key group;
                Vec.push groups group;
                group
          in
          if not (Vec.is_empty row.sub_rows) then begin
            group.has_sub_rows <- true;
            indexed := false
          end
        done;
        let group_rows = Vec.create () in
        Vec.iter groups (fun group ->
            let index = Vec.length group_rows in
            Vec.push group_rows (make_group group index column depth parent_id));
        group_rows
      end

    and make_group { key; group_id = id; members = rows; has_sub_rows } index column depth parent_id =
      let last = depth + 1 = Array.length existing_grouping in
      let flat_index = Vec.length flat_rows in
      (* A placeholder until the group's own row exists. *)
      Vec.push flat_rows (Vec.get rows 0);
      let leaf_rows = if has_sub_rows then Vec.create () else rows in
      let sub_rows =
        if not last then begin
          let sub_rows = group_up_recursively rows (depth + 1) (Some id) in
          if has_sub_rows then collect_leaf_rows rows leaf_rows;
          sub_rows
        end
        else if !indexed then begin
          let parent_id = Some id in
          for i = 0 to Vec.length rows - 1 do
            let row = Vec.get rows i in
            row.depth <- depth + 1;
            row.parent_id <- parent_id;
            Vec.push flat_rows row
          done;
          Vec.copy rows
        end
        else append_rows rows (depth + 1) (Some id) (if has_sub_rows then Some leaf_rows else None)
      in
      let original = (Vec.get leaf_rows 0).original in
      let row = Row.make ~column_count ~id ~original ~index ~depth ~parent_id in
      row.sub_rows <- sub_rows;
      row.group <-
        Some
          {
            grouping_column = column;
            grouping_value = key;
            leaf_rows;
            grouping = existing_grouping;
            grouping_depth = depth;
            grouped_rows = rows;
            grouped_sub_rows = sub_rows;
            grouped_values_cache = row.values_cache;
            aggregation_values_cache = None;
          };
      Vec.set flat_rows flat_index row;
      String_map.set rows_by_id id row;
      row
    in

    let rows = group_up_recursively row_model.rows 0 None in
    { rows; flat_rows; rows_by_id }
  end

(* Sorting *)

type resolved_sort = { column : Row.column; desc : bool }

let is_undefined : Cell.t -> bool = function Undefined -> true | _ -> false

let rec compare_rows_from i sorting (row_a : Row.t) (row_b : Row.t) =
  if i = Vec.length sorting then row_a.index - row_b.index
  else begin
    let { column; desc } = Vec.get sorting i in
    let sort_undefined = column.sort_undefined in
    let a_undefined = sort_undefined <> 0 && is_undefined (Row.get_value row_a column) in
    let b_undefined = sort_undefined <> 0 && is_undefined (Row.get_value row_b column) in
    let order =
      if a_undefined then if b_undefined then 0 else sort_undefined
      else if b_undefined then -sort_undefined
      else Sort_fns.compare row_a row_b column
    in
    if order = 0 then compare_rows_from (i + 1) sorting row_a row_b
    else if desc <> column.invert_sorting then -order
    else order
  end

let sorted sorting (row_model : t) get_column =
  let resolved_sorting = Vec.create () in
  Array.iter
    (fun ({ id; desc } : column_sort) ->
      match get_column id with
      | Some column -> Vec.push resolved_sorting { column; desc }
      | None -> ())
    sorting;
  if Vec.is_empty row_model.rows || Vec.is_empty resolved_sorting then row_model
  else begin
    let flat_rows = Vec.create () in
    let compare row_a row_b = compare_rows_from 0 resolved_sorting row_a row_b in
    (* Returns the sorted rows and whether any of them moved or changed. *)
    let rec sort_data rows =
      let sorted_data = Vec.copy rows in
      Vec.sort sorted_data compare;
      let changed = ref false in
      for i = 0 to Vec.length sorted_data - 1 do
        let row = Vec.get sorted_data i in
        if row != Vec.get rows i then changed := true;
        let flat_index = Vec.length flat_rows in
        Vec.push flat_rows row;
        if not (Vec.is_empty row.sub_rows) then begin
          let sub_rows, sub_rows_changed = sort_data row.sub_rows in
          if sub_rows_changed then begin
            let cloned = { row with sub_rows } in
            Vec.set sorted_data i cloned;
            Vec.set flat_rows flat_index cloned;
            changed := true
          end
        end
      done;
      (sorted_data, !changed)
    in
    let rows, _ = sort_data row_model.rows in
    { rows; flat_rows; rows_by_id = row_model.rows_by_id }
  end

(* Expanding *)

let is_expanded expanded (row : Row.t) =
  match expanded with
  | All -> true
  | Rows ids -> ( match String_map.find_opt ids row.id with Some value -> value | None -> false)

let expanded_rows expanded (row_model : t) =
  let nothing_expanded = match expanded with All -> false | Rows ids -> String_map.is_empty ids in
  if Vec.is_empty row_model.rows || nothing_expanded then row_model
  else begin
    let rows = Vec.create () in
    let rec handle_row (row : Row.t) =
      Vec.push rows row;
      if (not (Vec.is_empty row.sub_rows)) && is_expanded expanded row then
        Vec.iter row.sub_rows handle_row
    in
    Vec.iter row_model.rows handle_row;
    { row_model with rows }
  end

(* Pagination *)

let paginated (row_model : t) { page_index; page_size } =
  if Vec.is_empty row_model.rows then row_model
  else begin
    let start = page_size * page_index in
    let rows = Vec.slice row_model.rows start (start + page_size) in
    let flat_rows = Vec.create () and seen = String_set.create () in
    let rec handle_row (row : Row.t) =
      if not (String_set.mem seen row.id) then begin
        String_set.add seen row.id;
        Vec.push flat_rows row;
        if not (Vec.is_empty row.sub_rows) then Vec.iter row.sub_rows handle_row
      end
    in
    Vec.iter rows handle_row;
    { rows; flat_rows; rows_by_id = row_model.rows_by_id }
  end
