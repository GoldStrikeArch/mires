(* The parser works on byte offsets and converts them to the UTF-16 offsets of the contract where a
   position leaves it. *)

(* For every character outside ASCII, the offset of its end, and how many more bytes than UTF-16
   units precede that offset. Empty for ASCII text. *)
type t = { stops : int Dynarray.t; surpluses : int Dynarray.t }

let make text =
  let stops = Dynarray.create () and surpluses = Dynarray.create () in
  let rec scan index surplus =
    if index < String.length text then
      if Text.byte text index < 0x80 then scan (index + 1) surplus
      else
        let width = Text.width (Text.code_at text index) in
        let stop = index + width in
        let surplus = surplus + if width = 4 then 2 else width - 1 in
        Dynarray.add_last stops stop;
        Dynarray.add_last surpluses surplus;
        scan stop surplus
  in
  scan 0 0;
  { stops; surpluses }

let utf16 { stops; surpluses } offset =
  (* The number of characters that end at the offset or before it. *)
  let rec search low high =
    if low >= high then low
    else
      let middle = (low + high) / 2 in
      if Dynarray.get stops middle <= offset then search (middle + 1) high else search low middle
  in
  match search 0 (Dynarray.length stops) with
  | 0 -> offset
  | count -> offset - Dynarray.get surpluses (count - 1)
