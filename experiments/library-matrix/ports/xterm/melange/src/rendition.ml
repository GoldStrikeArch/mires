(* SGR. *)

open Attributes

let palette_keep = lnot (Color.mode_mask lor Color.palette_mask)
let palette16 word index = word land palette_keep lor Color.mode_p16 lor index

(** The mode is 2 for truecolor and 5 for the palette; anything else leaves the colour alone. *)
let update_color word mode (c1, c2, c3) =
  match mode with
  | 2 ->
      (word lor Color.mode_rgb) land lnot Color.rgb_mask
      lor ((c1 land 0xff) lsl 16)
      lor ((c2 land 0xff) lsl 8)
      lor (c3 land 0xff)
  | 5 -> word land palette_keep lor Color.mode_p256 lor (c1 land 0xff)
  | _ -> word

let underline attributes style =
  attributes.fg <-
    (match style with
    | No_underline -> attributes.fg land lnot Fg.underline
    | Single | Double | Curly | Dotted | Dashed -> attributes.fg lor Fg.underline);
  update_extended attributes (Extended.with_underline_style style attributes.extended)

let underline_style = function
  | 0 -> No_underline
  | 2 -> Double
  | 3 -> Curly
  | 4 -> Dotted
  | 5 -> Dashed
  | _ -> Single

let reset attributes =
  attributes.fg <- 0;
  attributes.bg <- 0;
  update_extended attributes
    (attributes.extended |> Extended.with_underline_style No_underline |> Extended.with_underline_color 0)

(** Reads a colour from [38], [48] or [58] on, in semicolon or colon form, and returns how many further parameters it
    took. The colours sit at 3 to 5; position 2 is the colour space, which only the colon form can have. *)
let extract_color attributes (params : Params.t) position =
  let length = 6 in
  (* One longer, since a sub-parameter can land just past the end. *)
  let accu = [| 0; 0; -1; 0; 0; 0; 0 |] in
  let color_space = ref 0 in

  let read_sub_params advance index =
    let count = Params.sub_params_count params index in
    let rec read i =
      if accu.(1) = 5 then color_space := 1;
      accu.(advance + i + 1 + !color_space) <- Params.get_sub_param params index i;
      let i = i + 1 in
      if i < count && i + advance + 1 + !color_space < length then read i
    in
    read 0
  in
  let rec read advance =
    let index = position + advance in
    accu.(advance + !color_space) <- Params.get params index;
    if Params.has_sub_params params index then begin
      read_sub_params advance index;
      advance
    end
    else if (accu.(1) = 5 && advance + !color_space >= 2) || (accu.(1) = 2 && advance + !color_space >= 5) then advance
    else begin
      if accu.(1) <> 0 then color_space := 1;
      let advance = advance + 1 in
      if position + advance < params.length && advance + !color_space < length then read advance else advance
    end
  in
  let advance = read 0 in

  let mode = accu.(1) in
  let colors = (max accu.(3) 0, max accu.(4) 0, max accu.(5) 0) in
  (match accu.(0) with
  | 38 -> attributes.fg <- update_color attributes.fg mode colors
  | 48 -> attributes.bg <- update_color attributes.bg mode colors
  | 58 ->
      let color = update_color (Extended.underline_color attributes.extended) mode colors in
      attributes.extended <- Extended.with_underline_color color attributes.extended
  | _ -> ());
  advance

(** Applies the attribute at a position and returns how many parameters it took. *)
let apply attributes params position =
  let set_fg flag = attributes.fg <- attributes.fg lor flag in
  let clear_fg flag = attributes.fg <- attributes.fg land lnot flag in
  let set_bg flag = attributes.bg <- attributes.bg lor flag in
  let clear_bg flag = attributes.bg <- attributes.bg land lnot flag in
  match Params.get params position with
  | 38 | 48 | 58 -> 1 + extract_color attributes params position
  | code ->
      (match code with
      | 0 -> reset attributes
      | 1 -> set_fg Fg.bold
      | 2 -> set_bg Bg.dim
      | 3 -> set_bg Bg.italic
      | 4 ->
          let has_style = Params.has_sub_params params position in
          underline attributes (if has_style then underline_style (Params.get_sub_param params position 0) else Single)
      | 5 -> set_fg Fg.blink
      | 7 -> set_fg Fg.inverse
      | 8 -> set_fg Fg.invisible
      | 9 -> set_fg Fg.strikethrough
      | 21 -> underline attributes Double
      | 22 ->
          clear_fg Fg.bold;
          clear_bg Bg.dim
      | 23 -> clear_bg Bg.italic
      | 24 -> underline attributes No_underline
      | 25 -> clear_fg Fg.blink
      | 27 -> clear_fg Fg.inverse
      | 28 -> clear_fg Fg.invisible
      | 29 -> clear_fg Fg.strikethrough
      | 39 -> clear_fg Color.mask
      | 49 -> clear_bg Color.mask
      | 53 -> set_bg Bg.overline
      | 55 -> clear_bg Bg.overline
      | 59 -> update_extended attributes (Extended.with_underline_color (-1) attributes.extended)
      | _ when code >= 30 && code <= 37 -> attributes.fg <- palette16 attributes.fg (code - 30)
      | _ when code >= 40 && code <= 47 -> attributes.bg <- palette16 attributes.bg (code - 40)
      | _ when code >= 90 && code <= 97 -> attributes.fg <- palette16 attributes.fg (code - 90 + 8)
      | _ when code >= 100 && code <= 107 -> attributes.bg <- palette16 attributes.bg (code - 100 + 8)
      | _ -> ());
      1

let char_attributes ({ attributes; _ } : State.t) (params : Params.t) =
  let rec apply_from position =
    if position < params.length then apply_from (position + apply attributes params position)
  in
  apply_from 0
