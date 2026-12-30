(* Realistic terminal output, one operation at a time. *)

open Output

type t = { random : Random.t; out : Output.t; mutable full_screen : bool }

let create seed = { random = Random.create seed; out = Output.create (); full_screen = false }

let repeat count f =
  for _ = 1 to count do
    f ()
  done

let words { random; out; _ } count =
  for i = 0 to count - 1 do
    if i > 0 then add_string out " ";
    add_string out (Random.pick random Vocabulary.phrases)
  done

(** Leaves the alternate screen before anything that belongs to the shell. *)
let shell generator =
  if generator.full_screen then begin
    generator.full_screen <- false;
    add_string generator.out
      "\x1b[?25h\x1b[?1049l\x1b[23;0;0t\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?1l\x1b>"
  end

let hyperlink { random; out; _ } =
  add_string out " \x1b]8;id=";
  add_int out (Random.below random 20);
  add_string out ";https://example.test/";
  add_string out (Random.pick random Vocabulary.phrases);
  add_string out "\x1b\\\x1b[4mopen\x1b[24m\x1b]8;;\x1b\\"

let progress { random; out; _ } =
  add_string out "\r\x1b[K\x1b[32m[";
  add_csi out (1 + Random.below random 20) "C";
  add_string out "] ";
  add_int out (Random.below random 100);
  add_string out "%\x1b[0m"

let field { random; out; _ } =
  add_string out " \x1b[3;38;2;";
  add_int out (Random.below random 256);
  add_string out ";";
  add_int out (Random.below random 256);
  add_string out ";";
  add_int out (Random.below random 256);
  add_string out "m";
  add_string out (Random.pick random Vocabulary.keys);
  add_string out "\x1b[23;39m=";
  add_int out (Random.below random 100000)

let log_line ({ random; out; _ } as generator) =
  add_string out "\x1b[90m2026-01-";
  add_int out (10 + Random.below random 20);
  add_string out "T";
  add_int out (10 + Random.below random 14);
  add_string out ":";
  add_int out (10 + Random.below random 50);
  add_string out "Z\x1b[39m ";
  let name, color = Random.pick random Vocabulary.levels in
  add_csi2 out 1 color "m";
  add_string out name;
  add_string out "\x1b[0m ";
  add_csi2 out 38 5 ";";
  add_int out (Random.below random 256);
  add_string out "m";
  add_string out (Random.pick random Vocabulary.phrases);
  add_string out "\x1b[m ";
  words generator (1 + Random.below random 4);
  (match Random.below random 8 with
  | 0 -> hyperlink generator
  | 1 -> repeat 3 (fun () -> progress generator)
  | _ -> repeat (Random.below random 3) (fun () -> field generator));
  add_string out "\r\n"

(** Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line. *)
let log generator =
  shell generator;
  repeat 8 (fun () -> log_line generator)

let table_row ({ random; out; _ } as generator) row cols =
  add_csi2 out row 1 "H\x1b(0x\x1b(B";
  add_csi2 out 38 5 ";";
  add_int out (Random.below random 256);
  add_string out "m";
  add_int out (1000 + Random.below random 60000);
  add_string out "\x1b[39m";
  add_csi out 12 "G";
  add_string out (Random.pick random Vocabulary.phrases);
  add_csi out 4 "X";
  add_csi out (2 + Random.below random 6) "C";
  add_csi2 out 48 5 ";";
  add_int out (16 + Random.below random 216);
  add_string out "m ";
  add_csi out (1 + Random.below random 12) "b\x1b[49m ";
  words generator (1 + Random.below random 2);
  add_string out "\x1b[K";
  add_csi2 out row cols "H\x1b(0x\x1b(B"

(** Changes a scroll region. *)
let region ({ random; out; _ } as generator) rows =
  add_csi2 out 4 (rows - 2) "r";
  add_csi2 out (rows - 2) 2 "H\n";
  words generator 1;
  add_csi2 out 5 3 "H";
  add_csi out (1 + Random.below random 2) "M";
  add_csi out (1 + Random.below random 2) "L";
  words generator 1;
  add_string out "\x1b[4;1H\x1bM\x1b[r"

(** One frame of a full-screen program: borders in the line-drawing charset, cursor addressing, repeated characters, a
    scroll region, inserted and deleted lines and characters. *)
let frame ({ random; out; _ } as generator) ~cols ~rows =
  if not generator.full_screen then begin
    generator.full_screen <- true;
    add_string out "\x1b[?1049h\x1b[22;0;0t\x1b[?1h\x1b=\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b]2;";
    add_string out (Random.pick random Vocabulary.phrases);
    add_string out " - monitor\x07"
  end;
  add_string out "\x1b[?2026h\x1b[?25l\x1b[H\x1b[7m ";
  words generator 2;
  add_string out "\x1b[K\x1b[0m\x1b[2;1H\x1b(0lq";
  add_csi out (max (cols - 3) 1) "bk\x1b(B";
  for row = 3 to rows - 2 do
    table_row generator row cols
  done;
  if rows > 6 then region generator rows;
  add_csi2 out (max (rows - 1) 1) 1 "H\x1b7";
  words generator 1;
  add_string out "\x1b8\x1b[4h> \x1b[4l";
  add_csi out (1 + Random.below random 4) "@";
  add_csi out (1 + Random.below random 4) "P";
  add_csi2 out rows 1 "H\x1b[48;2;";
  add_int out (Random.below random 256);
  add_string out ";40;80;97m\t";
  words generator 1;
  add_string out "\x1b[K\x1b[m\x1b[?2026l"

let unicode_line { random; out; _ } =
  (match Random.below random 4 with
  | 0 ->
      add_csi out 4 ":3;58:5:";
      add_int out (Random.below random 256);
      add_string out "m"
  | 1 ->
      add_string out "\x1b[9;53;58:2::";
      add_int out (Random.below random 256);
      add_string out ":20:30m"
  | _ -> ());
  repeat
    (6 + Random.below random 20)
    (fun () ->
      add_string out (Random.pick random Vocabulary.unicode_words);
      if Random.below random 3 > 0 then add_string out " ");
  add_string out "\x1b[0m\r\n"

(** Three lines of mixed scripts with extended underline attributes. *)
let unicode generator =
  shell generator;
  repeat 3 (fun () -> unicode_line generator)

(** One logical line that wraps over many rows, plain or with wide characters. *)
let long ({ random; out; _ } as generator) =
  shell generator;
  let is_wide = Random.below random 3 = 0 in
  repeat
    (10 + Random.below random 40)
    (fun () ->
      let use_unicode = is_wide && Random.below random 4 = 0 in
      add_string out (Random.pick random (if use_unicode then Vocabulary.unicode_words else Vocabulary.phrases));
      add_string out " ");
  add_string out "\r\n"
