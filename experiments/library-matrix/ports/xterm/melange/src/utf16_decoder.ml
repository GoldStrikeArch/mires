(* Incremental decoder from UTF-16 chunks to code points. It keeps a surrogate that is cut from its pair at the end of a
   chunk and drops byte order marks. *)

open Host

type t = { mutable interim : int option }

let create () = { interim = None }
let byte_order_mark = 0xfeff
let is_high_surrogate unit = unit >= 0xd800 && unit <= 0xdbff
let is_low_surrogate unit = unit >= 0xdc00 && unit <= 0xdfff
let join high low = ((high - 0xd800) * 0x400) + low - 0xdc00 + 0x10000

(** Decodes [input] from [first] up to, but not including, [last] and returns the number of code points written to
    [target]. Unpaired surrogates pass through. *)
let decode decoder input first last target =
  let size = ref 0 in
  let put codepoint =
    I32.set target !size codepoint;
    incr size
  in
  let put_pair high second =
    if is_low_surrogate second then put (join high second)
    else begin
      put high;
      put second
    end
  in
  let rec decode_from position =
    if position < last then begin
      let unit = Text.unit_at input position in
      if not (is_high_surrogate unit) then begin
        if unit <> byte_order_mark then put unit;
        decode_from (position + 1)
      end
      else if position + 1 < last then begin
        put_pair unit (Text.unit_at input (position + 1));
        decode_from (position + 2)
      end
      else decoder.interim <- Some unit
    end
  in
  (match decoder.interim with
  | Some high when first < last ->
      decoder.interim <- None;
      put_pair high (Text.unit_at input first);
      decode_from (first + 1)
  | _ -> decode_from first);
  !size
