(* quickselect 3.0.0: rearranges items so that all items in [left, k] are the smallest.
   The comparators are uncurried ([@u]): a plain OCaml function parameter is called through Curry. *)

let swap arr i j =
  let tmp = Vec.get arr i in
  Vec.set arr i (Vec.get arr j);
  Vec.set arr j tmp

let floor_int x = int_of_float (floor x)
let ceil_int x = int_of_float (ceil x)
let min_int = Js.Math.min_int
let max_int = Js.Math.max_int

let rec quickselect arr k left right (compare : ('a -> 'a -> float[@u])) =
  let left = ref left and right = ref right in
  while !right > !left do
    if !right - !left > 600 then begin
      let n = float_of_int (!right - !left + 1) and m = float_of_int (k - !left + 1) in
      let z = log n in
      let s = 0.5 *. exp (2. *. z /. 3.) in
      let sd = 0.5 *. sqrt (z *. s *. (n -. s) /. n) *. if m -. (n /. 2.) < 0. then -1. else 1. in
      let kf = float_of_int k in
      let new_left = max_int !left (floor_int (kf -. (m *. s /. n) +. sd)) in
      let new_right = min_int !right (floor_int (kf +. ((n -. m) *. s /. n) +. sd)) in
      quickselect arr k new_left new_right compare
    end;

    let t = Vec.get arr k in
    let i = ref !left and j = ref !right in

    swap arr !left k;
    if (compare (Vec.get arr !right) t [@u]) > 0. then swap arr !left !right;

    while !i < !j do
      swap arr !i !j;
      incr i;
      decr j;
      while (compare (Vec.get arr !i) t [@u]) < 0. do
        incr i
      done;
      while (compare (Vec.get arr !j) t [@u]) > 0. do
        decr j
      done
    done;

    if (compare (Vec.get arr !left) t [@u]) = 0. then swap arr !left !j
    else begin
      incr j;
      swap arr !j !right
    end;

    if !j <= k then left := !j + 1;
    if k <= !j then right := !j - 1
  done

(* Sorts an array so that items come in groups of n unsorted items, with groups sorted between
   each other; combines selection with a binary divide and conquer approach. *)
let multi_select arr left right n compare =
  let stack = Vec.create () in
  Vec.push stack left;
  Vec.push stack right;
  while not (Vec.is_empty stack) do
    let right = Vec.pop stack in
    let left = Vec.pop stack in
    if right - left > n then begin
      let mid = left + (ceil_int (float_of_int (right - left) /. float_of_int n /. 2.) * n) in
      quickselect arr mid left right compare;
      Vec.push stack left;
      Vec.push stack mid;
      Vec.push stack mid;
      Vec.push stack right
    end
  done
