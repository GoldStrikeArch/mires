(* Bit layout of a cell: a content word and two attribute words, plus underline and link data that only some cells
   carry. Integers are 32 bits wide in JavaScript. *)

module Content = struct
  let codepoint_mask = 0x1fffff
  let is_combined = 0x200000
  let has_content = 0x3fffff
  let width_mask = 0xc00000
  let width_shift = 22
end

module Color = struct
  let palette_mask = 0xff
  let rgb_mask = 0xffffff
  let mode_mask = 0x3000000
  let mode_p16 = 0x1000000
  let mode_p256 = 0x2000000
  let mode_rgb = 0x3000000
  let mask = 0x3ffffff
end

module Fg = struct
  let inverse = 0x4000000
  let bold = 0x8000000
  let underline = 0x10000000
  let blink = 0x20000000
  let invisible = 0x40000000

  (* Bit 31. The OCaml front end folds [1 lsl 31] to a constant that does not fit into 32 bits. *)
  let strikethrough = -0x80000000
end

module Bg = struct
  let italic = 0x4000000
  let dim = 0x8000000
  let has_extended = 0x10000000
  let protected = 0x20000000
  let overline = 0x40000000
end

type underline_style = No_underline | Single | Double | Curly | Dotted | Dashed

(** Underline style, underline colour and link of a cell. Lines share these values. *)
module Extended = struct
  type t = { bits : int; url_id : int }

  let none = { bits = 0; url_id = 0 }
  let style_mask = 0x1c000000
  let style_shift = 26

  let style_code = function
    | No_underline -> 0
    | Single -> 1
    | Double -> 2
    | Curly -> 3
    | Dotted -> 4
    | Dashed -> 5

  let with_underline_style style t =
    { t with bits = t.bits land lnot style_mask lor (style_code style lsl style_shift) }

  let with_underline_color color t = { t with bits = t.bits land lnot Color.mask lor (color land Color.mask) }
  let underline_color t = t.bits land Color.mask
  let is_empty t = t.bits land style_mask = 0 && t.url_id = 0

  (** The packed word; a linked cell reports a dashed underline. *)
  let packed t = if t.url_id = 0 then t.bits else (with_underline_style Dashed t).bits
end

type t = { mutable fg : int; mutable bg : int; mutable extended : Extended.t }

let create ?(fg = 0) ?(bg = 0) () = { fg; bg; extended = Extended.none }
let copy { fg; bg; extended } = { fg; bg; extended }
let is_protected t = t.bg land Bg.protected <> 0
let has_extended t = t.bg land Bg.has_extended <> 0

(** Replaces the extended attributes and keeps the flag that announces them in step. *)
let update_extended t extended =
  t.extended <- extended;
  t.bg <- (if Extended.is_empty extended then t.bg land lnot Bg.has_extended else t.bg lor Bg.has_extended)
