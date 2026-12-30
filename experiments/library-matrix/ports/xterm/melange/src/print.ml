open Host
open State

(** Continues in column [col] of the next row. *)
let wrap_cursor state col =
  let screen = screen state in
  screen.x <- col;
  screen.y <- screen.y + 1;
  if screen.y = screen.scroll_bottom + 1 then begin
    screen.y <- screen.y - 1;
    scroll state ~is_wrapped:true
  end
  else begin
    screen.y <- min screen.y (state.screens.rows - 1);
    (Screen.cursor_line screen).is_wrapped <- true
  end

(** Wraps in the middle of a character that is being extended, whose [old_width] cells move along. *)
let wrap_character state old_width =
  let screen = screen state in
  let old_line = Screen.cursor_line screen in
  let old_col = screen.x - old_width in
  wrap_cursor state old_width;
  if old_width > 0 then
    Buffer_line.copy_cells_from (Screen.cursor_line screen) old_line ~source_col:old_col ~col:0 ~count:old_width;
  for col = old_col to state.screens.cols - 1 do
    Buffer_line.set_codepoint old_line col 0 ~width:1 state.attributes
  done

(** Writes cells at the cursor: a character and, if it is wide, the empty cells behind it. *)
let put { attributes; _ } (screen : Screen.t) line codepoint width =
  Buffer_line.set_codepoint line screen.x codepoint ~width attributes;
  screen.x <- screen.x + 1

(** Prints a run of characters into the grid. *)
let print ({ attributes; modes; parser; screens = { cols; _ }; _ } as state) data first last =
  let screen = screen state in
  let line = ref (Screen.cursor_line screen) in
  mark_cursor_row state;

  (* Printing over the second half of a wide character clears the first. *)
  if screen.x > 0 && last > first && Buffer_line.width !line (screen.x - 1) = 2 then
    Buffer_line.set_codepoint !line (screen.x - 1) 0 ~width:1 attributes;

  let preceding = ref parser.preceding in
  for i = first to last - 1 do
    let code = I32.get data i in
    let code =
      match state.charsets.charset with Some charset when code < 127 -> Charset.translate charset code | _ -> code
    in
    let properties = Char_properties.create code ~preceding:!preceding in
    let width = Char_properties.width properties in
    let should_join = Char_properties.should_join properties in
    let old_width = if should_join then Char_properties.width !preceding else 0 in
    preceding := properties;

    let url_id = attributes.extended.url_id in
    if url_id <> 0 then Links.add_line state.links screen.markers url_id (Screen.row screen);

    let overflows = screen.x + width - old_width > cols in
    if overflows then
      if modes.wraparound then begin
        wrap_character state old_width;
        line := Screen.cursor_line screen
      end
      else screen.x <- cols - 1;

    if overflows && (not modes.wraparound) && width = 2 then
      (* A wide character is dropped where it can neither fit nor wrap. *)
      ()
    else if should_join && screen.x > 0 then begin
      let offset = if Buffer_line.width !line (screen.x - 1) > 0 then 1 else 2 in
      Buffer_line.add_codepoint !line (screen.x - offset) code ~width;
      for _ = old_width + 1 to width do
        put state screen !line 0 0
      done
    end
    else begin
      if modes.insert then begin
        Buffer_line.insert_cells !line screen.x (width - old_width) (Cell.empty attributes);
        if Buffer_line.width !line (cols - 1) = 2 then Buffer_line.set_codepoint !line (cols - 1) 0 ~width:1 attributes
      end;
      put state screen !line code width;
      for _ = 2 to width do
        put state screen !line 0 0
      done
    end
  done;
  parser.preceding <- !preceding;

  (* What is left of a wide character whose first half was overwritten. *)
  if
    screen.x < cols && last > first
    && Buffer_line.width !line screen.x = 0
    && not (Buffer_line.has_content !line screen.x)
  then Buffer_line.set_codepoint !line screen.x 0 ~width:1 attributes;
  mark_cursor_row state

let codepoints text =
  let rec collect codepoints position =
    if position >= Text.length text then Array.of_list (List.rev codepoints)
    else
      let codepoint = Text.codepoint_at text position in
      collect (codepoint :: codepoints) (position + if codepoint > 0xffff then 2 else 1)
  in
  collect [] 0

(** REP. *)
let repeat_preceding_character state params =
  let preceding = state.parser.preceding in
  if preceding <> Char_properties.none then begin
    let screen = screen state in
    let col = screen.x - Char_properties.width preceding in
    let codepoints = codepoints (Buffer_line.text (Screen.cursor_line screen) col) in
    let length = Array.length codepoints * Params.count params in
    let data = I32.create length in
    for i = 0 to length - 1 do
      I32.set data i codepoints.(i mod Array.length codepoints)
    done;
    print state data 0 length
  end
