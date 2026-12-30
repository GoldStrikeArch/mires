(* Incremental decoder from UTF-8 chunks to code points. It keeps a sequence that is cut at the end of a chunk and drops
   byte order marks. *)

open Host

type t = U8.t
(** The bytes of a sequence that was cut; 0 behind them. *)

let max_interim = 3
let create () : t = U8.create max_interim
let is_continuation byte = byte land 0xc0 = 0x80

(** The length of a sequence by its first byte; 4 for anything that is not 2 or 3. *)
let sequence_length byte = if byte land 0xe0 = 0xc0 then 2 else if byte land 0xf0 = 0xe0 then 3 else 4

(** Whether a sequence of [length] bytes may encode the code point. *)
let is_valid codepoint length =
  match length with
  | 2 -> codepoint >= 0x80
  | 3 ->
      codepoint >= 0x800
      && (codepoint < 0xd800 || codepoint > 0xdfff)
      && codepoint <> Utf16_decoder.byte_order_mark
  | _ -> codepoint >= 0x10000 && codepoint <= 0x10ffff

let append codepoint byte = (codepoint lsl 6) lor (byte land 0x3f)

(** The bits of the first byte. *)
let payload first length = first land (0x7f lsr length)

(** Decodes [input] from [first] up to, but not including, [last] and returns the number of code points written to
    [target]. Malformed sequences are skipped. *)
let decode (interim : t) input first last target =
  let size = ref 0 in
  let put codepoint =
    I32.set target !size codepoint;
    incr size
  in
  let is_ascii position = U8.get input position < 0x80 in
  let continues position = position < last && is_continuation (U8.get input position) in

  (* Puts a complete sequence that ends at [position] and returns where to go on. *)
  let finish codepoint length position =
    if is_valid codepoint length then begin
      put codepoint;
      position
    end
    else if length = 2 then position - 1
    else position
  in

  let rec decode_from position =
    if position < last then
      if
        (* ASCII, four at a time. *)
        position < last - 4
        && is_ascii position
        && is_ascii (position + 1)
        && is_ascii (position + 2)
        && is_ascii (position + 3)
      then begin
        for i = position to position + 3 do
          put (U8.get input i)
        done;
        decode_from (position + 4)
      end
      else begin
        let byte = U8.get input position in
        if byte < 0x80 then put byte;
        if byte < 0xc0 || byte >= 0xf8 then decode_from (position + 1)
        else
          let length = sequence_length byte in
          decode_sequence position length (payload byte length) (position + 1)
      end
  and decode_sequence start length codepoint position =
    if position = start + length then decode_from (finish codepoint length position)
    else if continues position then
      decode_sequence start length (append codepoint (U8.get input position)) (position + 1)
    else if position < last then
      (* The sequence ends early. *)
      decode_from position
    else U8.blit (U8.view input start last) interim 0
  in

  (* Goes on with the sequence that was cut before, of which [kept] bytes are in [interim]. *)
  let rec resume length codepoint kept missing position =
    if missing > 0 && continues position then begin
      let byte = U8.get input position in
      U8.set interim kept byte;
      resume length (append codepoint byte) (kept + 1) (missing - 1) (position + 1)
    end
    else if missing <= 0 || position < last then begin
      U8.fill interim 0 0 max_interim;
      decode_from (if missing <= 0 then finish codepoint length position else position)
    end
  in

  (* The original looks for the end of the kept bytes by their payload, so it also stops at a continuation byte 0x80 and
     then expects one byte too many. *)
  let rec read_interim codepoint kept =
    if kept < max_interim && U8.get interim kept land 0x3f <> 0 then
      read_interim (append codepoint (U8.get interim kept)) (kept + 1)
    else (codepoint, kept)
  in
  let byte = U8.get interim 0 in
  if byte <> 0 && first < last then begin
    let length = sequence_length byte in
    let codepoint, kept = read_interim (payload byte length) 1 in
    resume length codepoint kept (length - kept) first
  end
  else decode_from first;
  !size
