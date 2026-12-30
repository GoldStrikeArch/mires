(* The numeric parameters of a sequence; -1 stands for an empty sub-parameter. *)

open Host

(** Parameters and sub-parameters kept per sequence; more are ignored. *)
let max_length = 32

type t = {
  params : I32.t;
  mutable length : int;
  sub_params : I32.t;
  mutable sub_params_length : int;
  sub_params_start : I32.t;  (** Where the sub-parameters of each parameter start. *)
  sub_params_end : I32.t;
  mutable reject_digits : bool;
  mutable reject_sub_digits : bool;
  mutable digit_is_sub : bool;
}

let create () =
  {
    params = I32.create max_length;
    length = 0;
    sub_params = I32.create max_length;
    sub_params_length = 0;
    sub_params_start = I32.create max_length;
    sub_params_end = I32.create max_length;
    reject_digits = false;
    reject_sub_digits = false;
    digit_is_sub = false;
  }

let clone t =
  {
    t with
    params = I32.copy t.params max_length;
    sub_params = I32.copy t.sub_params max_length;
    sub_params_start = I32.copy t.sub_params_start max_length;
    sub_params_end = I32.copy t.sub_params_end max_length;
  }

(** 0 for a parameter that is missing. *)
let get t index = if index < t.length then I32.get t.params index else 0

(** The first parameter, with 0 read as 1. *)
let count t = max (get t 0) 1

(** Calls [f] with every parameter. *)
let iter f t =
  for i = 0 to t.length - 1 do
    f (I32.get t.params i)
  done

let sub_params_count t index = I32.get t.sub_params_end index - I32.get t.sub_params_start index
let has_sub_params t index = sub_params_count t index > 0
let get_sub_param t index sub_index = I32.get t.sub_params (I32.get t.sub_params_start index + sub_index)

let add_param t value =
  t.digit_is_sub <- false;
  if t.length >= max_length then t.reject_digits <- true
  else begin
    I32.set t.sub_params_start t.length t.sub_params_length;
    I32.set t.sub_params_end t.length t.sub_params_length;
    I32.set t.params t.length value;
    t.length <- t.length + 1
  end

let add_sub_param t value =
  t.digit_is_sub <- true;
  if t.length > 0 then
    if t.reject_digits || t.sub_params_length >= max_length then t.reject_sub_digits <- true
    else begin
      I32.set t.sub_params t.sub_params_length value;
      t.sub_params_length <- t.sub_params_length + 1;
      I32.set t.sub_params_end (t.length - 1) t.sub_params_length
    end

(** The largest value of a parameter. *)
let max_value = 0x7fffffff

(** Appends a decimal digit, up to [max_value]. *)
let append_digit value digit = if value > (max_value - digit) / 10 then max_value else (value * 10) + digit

let add_digit t digit =
  let store, length = if t.digit_is_sub then (t.sub_params, t.sub_params_length) else (t.params, t.length) in
  if (not t.reject_digits) && length > 0 && not (t.digit_is_sub && t.reject_sub_digits) then
    let current = I32.get store (length - 1) in
    I32.set store (length - 1) (if current = -1 then digit else append_digit current digit)

(** Zero default mode: the first parameter is 0 until digits arrive. *)
let reset t =
  t.length <- 0;
  t.sub_params_length <- 0;
  t.reject_digits <- false;
  t.reject_sub_digits <- false;
  t.digit_is_sub <- false;
  add_param t 0
