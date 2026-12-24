(* The built-in sorting functions, in ascending order. *)

let compare_text (a : string) b = if String.equal a b then 0 else if a > b then 1 else -1
let compare_number (a : float) b = if a = b then 0 else if a > b then 1 else -1

let compare_basic (a : Cell.t) (b : Cell.t) =
  match (a, b) with
  | Number a, Number b -> compare_number a b
  | Text a, Text b -> compare_text a b
  | Undefined, Undefined -> 0
  | _ -> -1

let to_string (value : Cell.t) =
  match value with
  | Text text -> text
  | Number number when Float.is_finite number -> Text.of_float number
  | Number _ | Undefined | Unset -> ""

let[@inline] is_digit code = code lxor 48 <= 9

(* [parseInt] of a run of digits *)
let parse_digits text start stop = Text.to_float (String.sub text start (stop - start))

let rec count_chunks text index was_digit chunks =
  if index >= String.length text then chunks
  else
    let digit = is_digit (Text.code_at text index) in
    if digit <> was_digit then count_chunks text (index + 1) digit (chunks + 1)
    else if chunks = 0 then 1
    else count_chunks text (index + 1) digit chunks

let count_remaining_chunks text index =
  if index > 0 then count_chunks text index (is_digit (Text.code_at text (index - 1))) 0
  else if String.length text > 0 then
    (* The first character always starts a chunk. *)
    count_chunks text 1 (is_digit (Text.code_at text 0)) 1
  else 0

let[@inline] lower code = if code > 64 && code < 91 then code + 32 else code

(* Compares runs of digits as numbers and the other characters one by one. *)
let rec compare_chunks ~ignore_case a b =
  let a_length = String.length a and b_length = String.length b in
  let ai = ref 0 and bi = ref 0 in
  let decided = ref false and order = ref 0 in
  while (not !decided) && !ai < a_length && !bi < b_length do
    let ac = Text.code_at a !ai and bc = Text.code_at b !bi in
    if not (is_digit ac) then begin
      if ac <> bc || ac = 931 then
        if is_digit bc then begin
          decided := true;
          order := if !ai > 0 then 1 else -1
        end
        else if ignore_case && (ac > 127 || bc > 127) then begin
          decided := true;
          order := compare_chunks ~ignore_case:false (Text.lowercase a) (Text.lowercase b)
        end
        else begin
          let ac = if ignore_case then lower ac else ac in
          let bc = if ignore_case then lower bc else bc in
          if ac <> bc then begin
            decided := true;
            order := if ac > bc then 1 else -1
          end
        end;
      incr ai;
      incr bi
    end
    else if not (is_digit bc) then begin
      decided := true;
      order := if !ai > 0 then -1 else 1
    end
    else begin
      let a_start = !ai and b_start = !bi in
      let a_number = ref (float_of_int (ac - 48)) in
      let digits = ref true in
      incr ai;
      while !digits && !ai < a_length do
        let code = Text.code_at a !ai in
        digits := is_digit code;
        if !digits then begin
          a_number := (!a_number *. 10.) +. float_of_int (code - 48);
          incr ai
        end
      done;
      let b_number = ref (float_of_int (bc - 48)) in
      let digits = ref true in
      incr bi;
      while !digits && !bi < b_length do
        let code = Text.code_at b !bi in
        digits := is_digit code;
        if !digits then begin
          b_number := (!b_number *. 10.) +. float_of_int (code - 48);
          incr bi
        end
      done;
      if !a_number >= 1e15 then a_number := parse_digits a a_start !ai;
      if !b_number >= 1e15 then b_number := parse_digits b b_start !bi;
      if !a_number <> !b_number then begin
        decided := true;
        order := if !a_number > !b_number then 1 else -1
      end
    end
  done;
  if !decided then !order else count_remaining_chunks a !ai - count_remaining_chunks b !bi

let is_safe_integer number = Float.is_integer number && Float.abs number <= 9007199254740991.

let compare_alphanumeric (a : Cell.t) (b : Cell.t) =
  match (a, b) with
  | Number a, Number b when is_safe_integer a && is_safe_integer b && a >= 0. && b >= 0. ->
      compare_number a b
  | _ -> compare_chunks ~ignore_case:true (to_string a) (to_string b)

(* Compares two rows by a column with the column's sorting function. *)
let compare row_a row_b (column : Row.column) =
  let a = Row.get_value row_a column in
  let b = Row.get_value row_b column in
  match column.sort_fn with
  | Text ->
      let a = Text.lowercase (to_string a) in
      compare_text a (Text.lowercase (to_string b))
  | Alphanumeric -> compare_alphanumeric a b
  | Basic -> compare_basic a b
