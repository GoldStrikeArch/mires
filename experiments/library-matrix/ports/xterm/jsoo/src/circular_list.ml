(* A list with a maximum length that drops items at the start when it overflows. *)

(** Told about every change that moves items to other indexes. *)
type observer = {
  on_trim : int -> unit;
  on_insert : index:int -> amount:int -> unit;
  on_delete : index:int -> amount:int -> unit;
}

type 'a t = {
  mutable slots : 'a option array;
  mutable start : int;
  mutable length : int;  (** Growing leaves new items missing; they must be set. *)
  observer : observer;
}

let create max_length observer = { slots = Array.make max_length None; start = 0; length = 0; observer }
let max_length list = Array.length list.slots
let is_full list = list.length = max_length list
let slot list index = (list.start + index) mod max_length list

(** Past the end, a slot may still hold an item that was popped or moved away. *)
let get_opt list index = list.slots.(slot list index)

let get list index = Option.get (get_opt list index)
let set list index value = list.slots.(slot list index) <- Some value

(** Moves an item, or its absence. *)
let move list ~from ~into = list.slots.(slot list into) <- get_opt list from

(** Sets a slot by an index that may lie before the first item. As in the original, which has no bounds check, such an
    item lands on the end of the ring once the ring has turned. *)
let set_unchecked list index value =
  let slot = slot list index in
  if slot >= 0 then list.slots.(slot) <- Some value

let set_max_length list new_max_length =
  if new_max_length <> max_length list then begin
    list.slots <- Array.init new_max_length (fun i -> if i < list.length then get_opt list i else None);
    list.start <- 0
  end

let advance list = list.start <- (list.start + 1) mod max_length list

let push list value =
  set list list.length value;
  if is_full list then begin
    advance list;
    list.observer.on_trim 1
  end
  else list.length <- list.length + 1

(** Drops the first item of a full list and returns its slot's item, now the last, for reuse. *)
let recycle list =
  advance list;
  list.observer.on_trim 1;
  get list (list.length - 1)

let pop list = list.length <- list.length - 1

let remove list index =
  for i = index to list.length - 2 do
    move list ~from:(i + 1) ~into:i
  done;
  list.length <- list.length - 1;
  list.observer.on_delete ~index ~amount:1

let insert list index value =
  for i = list.length - 1 downto index do
    move list ~from:i ~into:(i + 1)
  done;
  set list index value;
  list.observer.on_insert ~index ~amount:1;
  if is_full list then begin
    list.start <- list.start + 1;
    list.observer.on_trim 1
  end
  else list.length <- list.length + 1

let trim_start list count =
  let trimmed = min count list.length in
  list.start <- list.start + trimmed;
  list.length <- list.length - trimmed;
  list.observer.on_trim trimmed

(** Moves [count] items by one index, over the item before them. *)
let shift_down list first count =
  for i = first to first + count - 1 do
    move list ~from:i ~into:(i - 1)
  done

(** Moves [count] items by one index, over the item after them. *)
let shift_up list first count =
  for i = first + count - 1 downto first do
    move list ~from:i ~into:(i + 1)
  done
