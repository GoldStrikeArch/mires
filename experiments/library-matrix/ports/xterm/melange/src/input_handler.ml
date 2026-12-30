(* Which sequence runs which handler. *)

open State

let register_csi state =
  (* These always handle their sequence. *)
  let on id handler =
    Escape_parser.on_csi state.parser id (fun params ->
        handler state params;
        true)
  in
  on "@" Editing.insert_chars;
  on " @" Editing.scroll_left;
  on "A" Cursor.cursor_up;
  on " A" Editing.scroll_right;
  on "B" Cursor.cursor_down;
  on "C" Cursor.cursor_forward;
  on "D" Cursor.cursor_backward;
  on "E" Cursor.cursor_next_line;
  on "F" Cursor.cursor_preceding_line;
  on "G" Cursor.cursor_char_absolute;
  on "H" Cursor.cursor_position;
  on "I" Cursor.cursor_forward_tab;
  on "J" (Editing.erase_in_display ~respect_protect:false);
  on "?J" (Editing.erase_in_display ~respect_protect:true);
  on "K" (Editing.erase_in_line ~respect_protect:false);
  on "?K" (Editing.erase_in_line ~respect_protect:true);
  on "L" Editing.insert_lines;
  on "M" Editing.delete_lines;
  on "P" Editing.delete_chars;
  on "S" Editing.scroll_up;
  on "T" Editing.scroll_down;
  on "X" Editing.erase_chars;
  on "Z" Cursor.cursor_backward_tab;
  on "`" Cursor.cursor_char_absolute;
  on "a" Cursor.cursor_forward;
  on "b" Print.repeat_preceding_character;
  on "c" Reports.device_attributes_primary;
  on ">c" Reports.device_attributes_secondary;
  on "d" Cursor.line_position_absolute;
  on "e" Cursor.vertical_position_relative;
  on "f" Cursor.cursor_position;
  on "g" Cursor.tab_clear;
  on "h" (Mode_handlers.change_mode true);
  on "?h" Mode_handlers.set_mode_private;
  on "l" (Mode_handlers.change_mode false);
  on "?l" Mode_handlers.reset_mode_private;
  on "m" Rendition.char_attributes;
  on "n" Reports.device_status;
  on "?n" Reports.device_status_private;
  on "!p" Mode_handlers.soft_reset;
  on " q" Mode_handlers.set_cursor_style;
  on "r" Cursor.set_scroll_region;
  on "s" (fun state _ -> Cursor.save_cursor state);
  on "u" (fun state _ -> Cursor.restore_cursor state);
  on "'}" Editing.insert_columns;
  on "'~" Editing.delete_columns;
  on "\"q" Editing.select_protected;
  on "$p" Reports.request_mode;
  on "?$p" Reports.request_mode_private

let register_execute state =
  let on code handler = Escape_parser.on_execute state.parser code (fun () -> handler state) in
  on 0x08 Cursor.backspace;
  on 0x09 Cursor.tab;
  on 0x0a Cursor.line_feed;
  on 0x0b Cursor.line_feed;
  on 0x0c Cursor.line_feed;
  on 0x0d Cursor.carriage_return;
  on 0x0e (fun { charsets; _ } -> Charset.Slots.set_level charsets 1);
  on 0x0f (fun { charsets; _ } -> Charset.Slots.set_level charsets 0);
  on 0x84 Cursor.index;
  on 0x85 Cursor.next_line;
  on 0x88 Cursor.tab_set

(** Intermediates that designate a character set, with the slot they designate it to. *)
let charset_slots = [ ("(", 0); (")", 1); ("*", 2); ("+", 3); ("-", 1); (".", 2) ]

let register_esc state =
  let on id handler = Escape_parser.on_esc state.parser id (fun () -> handler state) in
  on "7" Cursor.save_cursor;
  on "8" Cursor.restore_cursor;
  on "D" Cursor.index;
  on "E" Cursor.next_line;
  on "H" Cursor.tab_set;
  on "M" Cursor.reverse_index;
  on "=" (fun { modes; _ } -> modes.application_keypad <- true);
  on ">" (fun { modes; _ } -> modes.application_keypad <- false);
  on "c" full_reset;
  List.iter
    (fun (id, level) -> on id (fun { charsets; _ } -> Charset.Slots.set_level charsets level))
    [ ("n", 2); ("o", 3); ("|", 3); ("}", 2); ("~", 1) ];
  let select_default { charsets; _ } =
    Charset.Slots.set_level charsets 0;
    Charset.Slots.designate charsets 0 None
  in
  on "%@" select_default;
  on "%G" select_default;
  List.iter
    (fun (intermediate, slot) ->
      List.iter
        (fun (final, charset) ->
          on (intermediate ^ final) (fun { charsets; _ } -> Charset.Slots.designate charsets slot charset))
        Charset.by_final_byte)
    charset_slots;
  on "#8" Editing.screen_alignment_pattern

let register_strings state =
  let on id handler =
    Escape_parser.on_osc state.parser id (fun data ->
        handler data;
        true)
  in
  on 0 (fun data ->
      state.window_title <- data;
      state.icon_name <- data);
  on 1 (fun data -> state.icon_name <- data);
  on 2 (fun data -> state.window_title <- data);
  Escape_parser.on_osc state.parser 8 (Reports.set_hyperlink state);
  Escape_parser.on_dcs state.parser "$q" (fun data _ ->
      Reports.request_status_string state data;
      true)

let create options ~cols ~rows ~on_reply =
  let state = State.create options ~cols ~rows ~on_reply in
  Escape_parser.set_print_handler state.parser (Print.print state);
  register_csi state;
  register_execute state;
  register_esc state;
  register_strings state;
  state
