open Model

let common_start a b =
  let shorter = min (Text.length a) (Text.length b) in
  let rec go i = if i < shorter && Text.unit_at a i = Text.unit_at b i then go (i + 1) else i in
  let i = go 0 in
  let splits_pair =
    i > 0 && i < shorter && Text.is_high_surrogate (Text.unit_at a (i - 1)) && Text.is_low_surrogate (Text.unit_at a i)
  in
  if splits_pair then i - 1 else i

let common_end a b =
  let length_a = Text.length a and length_b = Text.length b in
  let shorter = min length_a length_b in
  let rec go n =
    if n < shorter && Text.unit_at a (length_a - n - 1) = Text.unit_at b (length_b - n - 1) then go (n + 1) else n
  in
  let n = go 0 in
  let splits_pair =
    n > 0 && n < shorter
    && Text.is_high_surrogate (Text.unit_at a (length_a - n - 1))
    && Text.is_low_surrogate (Text.unit_at a (length_a - n))
  in
  if splits_pair then n - 1 else n

(* The first position where two fragments differ. *)
let rec find_start a b pos =
  let count_a = Fragment.child_count a and count_b = Fragment.child_count b in
  let rec go i pos =
    if i = count_a || i = count_b then if count_a = count_b then None else Some pos
    else
      let child_a = Fragment.child a i in
      match find_start_in child_a (Fragment.child b i) pos with
      | Some _ as found -> found
      | None -> go (i + 1) (pos + node_size child_a)
  in
  go 0 pos

and find_start_in a b pos =
  if a == b then None
  else if not (Fragment.same_markup a b) then Some pos
  else
    match (a.body, b.body) with
    | Text text_a, Text text_b -> if Text.equal text_a text_b then None else Some (pos + common_start text_a text_b)
    | _ -> find_start (content a) (content b) (pos + 1)

(* The last position where two fragments differ, in each of them. *)
let rec find_end a b pos_a pos_b =
  let rec go count_a count_b pos_a pos_b =
    if count_a = 0 || count_b = 0 then if count_a = count_b then None else Some (pos_a, pos_b)
    else
      let child_a = Fragment.child a (count_a - 1) in
      match find_end_in child_a (Fragment.child b (count_b - 1)) pos_a pos_b with
      | Some _ as found -> found
      | None ->
          let size = node_size child_a in
          go (count_a - 1) (count_b - 1) (pos_a - size) (pos_b - size)
  in
  go (Fragment.child_count a) (Fragment.child_count b) pos_a pos_b

and find_end_in a b pos_a pos_b =
  if a == b then None
  else if not (Fragment.same_markup a b) then Some (pos_a, pos_b)
  else
    match (a.body, b.body) with
    | Text text_a, Text text_b ->
        if Text.equal text_a text_b then None
        else
          let same = common_end text_a text_b in
          Some (pos_a - same, pos_b - same)
    | _ -> find_end (content a) (content b) (pos_a - 1) (pos_b - 1)
