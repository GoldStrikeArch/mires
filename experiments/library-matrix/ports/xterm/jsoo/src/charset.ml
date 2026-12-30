(* National and line-drawing character sets. *)

module Int_map = Map.Make (Int)

type t = int Int_map.t
(** The characters that a set replaces. *)

(** From pairs of characters in UTF-8. *)
let of_pairs pairs : t =
  let decode position =
    let decoded = String.get_utf_8_uchar pairs position in
    (Uchar.to_int (Uchar.utf_decode_uchar decoded), position + Uchar.utf_decode_length decoded)
  in
  let rec add charset position =
    if position >= String.length pairs then charset
    else
      let from, position = decode position in
      let into, position = decode position in
      add (Int_map.add from into charset) position
  in
  add Int_map.empty 0

let translate (charset : t) code = Option.value (Int_map.find_opt code charset) ~default:code

let line_drawing = of_pairs "`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·"
let british = of_pairs "#£"
let dutch = of_pairs "#£@¾[i\\½]|{¨|f}¼~´"
let finnish = of_pairs "[Ä\\Ö]Å^Ü`é{ä|ö}å~ü"
let french = of_pairs "#£@à[°\\ç]§{é|ù}è~¨"
let french_canadian = of_pairs "@à[â\\ç]ê^î`ô{é|ù}è~û"
let german = of_pairs "@§[Ä\\Ö]Ü{ä|ö}ü~ß"
let italian = of_pairs "#£@§[°\\ç]é`ù{à|ò}è~ì"
let norwegian_danish = of_pairs "@Ä[Æ\\Ø]Å^Ü`ä{æ|ø}å~ü"
let spanish = of_pairs "#£@§[¡\\Ñ]¿{°|ñ}ç"
let swedish = of_pairs "@É[Ä\\Ö]Å^Ü`é{ä|ö}å~ü"
let swiss = of_pairs "#ù@à[é\\ç]ê^î_è`ô{ä|ö}ü~û"

(** By the final byte of a designation. US ASCII has no table. *)
let by_final_byte =
  [
    ("0", Some line_drawing);
    ("A", Some british);
    ("4", Some dutch);
    ("5", Some finnish);
    ("C", Some finnish);
    ("R", Some french);
    ("Q", Some french_canadian);
    ("K", Some german);
    ("Y", Some italian);
    ("6", Some norwegian_danish);
    ("E", Some norwegian_danish);
    ("Z", Some spanish);
    ("7", Some swedish);
    ("H", Some swedish);
    ("=", Some swiss);
    ("B", None);
  ]

(** The designated sets G0 to G3 and the one in use. *)
module Slots = struct
  type charset = t
  type t = { mutable charset : charset option; mutable level : int; designated : charset option array }

  let create () = { charset = None; level = 0; designated = Array.make 4 None }

  let reset slots =
    slots.charset <- None;
    slots.level <- 0;
    Array.fill slots.designated 0 4 None

  let set_level slots level =
    slots.level <- level;
    slots.charset <- slots.designated.(level)

  let designate slots level charset =
    slots.designated.(level) <- charset;
    if slots.level = level then slots.charset <- charset
end
