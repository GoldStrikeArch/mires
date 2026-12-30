(* fractional-indexing 3.2: strings that sort between two others. A key is an integer part, whose
   first character gives its length, and a fraction. *)

exception Invalid_key of string

let digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
let base = String.length digits
let smallest_integer = "A" ^ String.make 26 '0'
let from text start = if start >= String.length text then "" else String.sub text start (String.length text - start)
let digit value = String.make 1 digits.[value]

let digit_of char =
  match String.index_opt digits char with
  | Some value -> value
  | None -> raise (Invalid_key (Printf.sprintf "invalid digit: %c" char))

let ends_with_zero = String.ends_with ~suffix:"0"

(* A fraction between two fractions; without [b], between [a] and 1. *)
let rec midpoint a b =
  (match b with
  | Some b when String.compare a b >= 0 -> raise (Invalid_key (a ^ " >= " ^ b))
  | _ -> ());
  if ends_with_zero a || Option.fold ~none:false ~some:ends_with_zero b then
    raise (Invalid_key "trailing zero");
  (* [a] counts as followed by zeros. *)
  let digit_at text i = if i < String.length text then text.[i] else '0' in
  let rec common_prefix b n =
    if n < String.length b && digit_at a n = b.[n] then common_prefix b (n + 1) else n
  in
  match Option.map (fun b -> (b, common_prefix b 0)) b with
  | Some (b, n) when n > 0 -> String.sub b 0 n ^ midpoint (from a n) (Some (from b n))
  | _ -> (
      let digit_a = if String.equal a "" then 0 else digit_of a.[0] in
      let digit_b = match b with Some b -> digit_of b.[0] | None -> base in
      if digit_b - digit_a > 1 then (* half is rounded up *) digit ((digit_a + digit_b + 1) / 2)
      else
        match b with
        | Some b when String.length b > 1 -> String.sub b 0 1
        | _ -> digit digit_a ^ midpoint (from a 1) None)

let integer_length key =
  match key.[0] with
  | 'a' .. 'z' as head -> Char.code head - Char.code 'a' + 2
  | 'A' .. 'Z' as head -> Char.code 'Z' - Char.code head + 2
  | head -> raise (Invalid_key (Printf.sprintf "invalid order key head: %c" head))

(* The integer part and the fraction. *)
let split key =
  let length = integer_length key in
  if length > String.length key then raise (Invalid_key ("invalid order key: " ^ key));
  (String.sub key 0 length, from key length)

let validate key =
  let _, fraction = split key in
  if String.equal key smallest_integer || ends_with_zero fraction then
    raise (Invalid_key ("invalid order key: " ^ key))

(* Adds [by] to the digits. The flag says that the result needs another length. *)
let step text ~wrapped ~wrap_to ~by =
  let digits_of = Array.init (String.length text) (fun i -> digit_of text.[i]) in
  let rec go i =
    if i < 0 then true
    else if digits_of.(i) = wrapped then begin
      digits_of.(i) <- wrap_to;
      go (i - 1)
    end
    else begin
      digits_of.(i) <- digits_of.(i) + by;
      false
    end
  in
  let overflows = go (Array.length digits_of - 1) in
  (String.concat "" (Array.to_list (Array.map digit digits_of)), overflows)

let next_head head by = String.make 1 (Char.chr (Char.code head + by))
let without_last text = String.sub text 0 (String.length text - 1)

let increment integer =
  match (integer.[0], step (from integer 1) ~wrapped:(base - 1) ~wrap_to:0 ~by:1) with
  | head, (rest, false) -> Some (String.make 1 head ^ rest)
  | 'Z', _ -> Some "a0"
  | 'z', _ -> None
  | ('a' .. 'y' as head), (rest, true) -> Some (next_head head 1 ^ rest ^ "0")
  | head, (rest, true) -> Some (next_head head 1 ^ without_last rest)

let decrement integer =
  match (integer.[0], step (from integer 1) ~wrapped:0 ~wrap_to:(base - 1) ~by:(-1)) with
  | head, (rest, false) -> Some (String.make 1 head ^ rest)
  | 'a', _ -> Some "Zz"
  | 'A', _ -> None
  | ('B' .. 'Z' as head), (rest, true) -> Some (next_head head (-1) ^ rest ^ "z")
  | head, (rest, true) -> Some (next_head head (-1) ^ without_last rest)

(* [generateKeyBetween]: without a bound, the key is open on that side. *)
let between a b =
  Option.iter validate a;
  Option.iter validate b;
  match (a, b) with
  | None, None -> "a0"
  | None, Some b -> (
      let integer, fraction = split b in
      if String.equal integer smallest_integer then integer ^ midpoint "" (Some fraction)
      else if String.compare integer b < 0 then integer
      else
        match decrement integer with
        | Some key -> key
        | None -> raise (Invalid_key "cannot decrement any more"))
  | Some a, None -> (
      let integer, fraction = split a in
      match increment integer with Some key -> key | None -> integer ^ midpoint fraction None)
  | Some a, Some b -> (
      if String.compare a b >= 0 then raise (Invalid_key (a ^ " >= " ^ b));
      let integer_a, fraction_a = split a and integer_b, fraction_b = split b in
      if String.equal integer_a integer_b then integer_a ^ midpoint fraction_a (Some fraction_b)
      else
        match increment integer_a with
        | Some key when String.compare key b < 0 -> key
        | Some _ -> integer_a ^ midpoint fraction_a None
        | None -> raise (Invalid_key "cannot increment any more"))

(* [generateNKeysBetween]: [count] keys in order. *)
let rec many_between a b count =
  if count = 0 then [||]
  else
    let key = between a b in
    if count = 1 then [| key |]
    else
      match (a, b) with
      | _, None ->
          let keys = Array.make count key in
          for i = 1 to count - 1 do
            keys.(i) <- between (Some keys.(i - 1)) None
          done;
          keys
      | None, Some _ ->
          let keys = Array.make count key in
          for i = count - 2 downto 0 do
            keys.(i) <- between None (Some keys.(i + 1))
          done;
          keys
      | Some _, Some _ ->
          let middle = count / 2 in
          let before = many_between a (Some key) middle in
          let after = many_between (Some key) b (count - middle - 1) in
          Array.concat [ before; [| key |]; after ]
