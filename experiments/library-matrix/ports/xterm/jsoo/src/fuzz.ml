(* The random part of the corpus: any sequence, valid or not. *)

open Output

let finals =
  [|
    "@"; " @"; "A"; " A"; "B"; "C"; "D"; "E"; "F"; "G"; "H"; "H"; "I"; "J"; "?J"; "K"; "?K"; "L";
    "M"; "P"; "S"; "T"; "X"; "Z"; "`"; "a"; "b"; "c"; ">c"; "d"; "e"; "f"; "g"; "n"; "?n"; "!p";
    " q"; "r"; "r"; "s"; "u"; "t"; "'}"; "'~"; "\"q"; "y"; "=z"; "#%x";
  |]

let colors =
  [|
    "38;5;200"; "48;5;17"; "38;2;1;2;3"; "48;2;250;128;7"; "38:5:99"; "48:2::9:8:7"; "38:2:9:8:7";
    "58:5:130"; "58:2::1:2:3"; "58;5;44"; "38"; "48;5"; "38;7"; "59"; "39"; "49"; "58;2;5";
  |]

let modes =
  [|
    1; 2; 3; 6; 6; 7; 9; 12; 25; 45; 45; 47; 66; 1000; 1002; 1003; 1004; 1005; 1006; 1015; 1016;
    1047; 1048; 1049; 2004; 2026; 8; 67; 77;
  |]

let controls =
  [|
    7; 8; 9; 10; 11; 12; 13; 14; 15; 0; 24; 26; 27; 127;
  |]

let escapes =
  [|
    "\x1b7"; "\x1b8"; "\x1bD"; "\x1bE"; "\x1bH"; "\x1bM"; "\x1b="; "\x1b>"; "\x1bc"; "\x1bn"; "\x1bo";
    "\x1b|"; "\x1b}"; "\x1b~"; "\x1b%@"; "\x1b%G"; "\x1b(0"; "\x1b(B"; "\x1b)0"; "\x1b)A"; "\x1b*4";
    "\x1b+5"; "\x1b-C"; "\x1b.R"; "\x1b/Q"; "\x1b(K"; "\x1b(Y"; "\x1b(E"; "\x1b(6"; "\x1b(Z"; "\x1b(H";
    "\x1b(7"; "\x1b(="; "\x1b(<"; "\x1b#8"; "\x1b#3"; "\x1b\\"; "\x1bz"; "\u{9b}2C"; "\u{84}"; "\u{85}";
    "\u{88}";
  |]

let strings =
  [|
    "\x1b]0;both\x07"; "\x1b]1;icon\x1b\\"; "\x1b]2;títle 端\x07"; "\x1b]2;aborted\x18"; "\x1b]2\x07";
    "\x1b]7;file://host/dir\x07"; "\x1b]x;y\x07"; "\x1b]8;;https://a.test\x07";
    "\x1b]8;id=7;https://b.test/x;y\x07"; "\x1b]8;k=v:id=;https://c.test\x07"; "\x1b]8;;\x07"; "\x1b]8;x;\x07";
    "\x1b]8\x07"; "\u{9d}2;c1\u{9c}"; "\x1bP$qm\x1b\\"; "\x1bP$qr\x1b\\"; "\x1bP$q\"q\x1b\\";
    "\x1bP$q\"p\x1b\\"; "\x1bP$q q\x1b\\"; "\x1bP$qz\x1b\\"; "\x1bP$qr\x18"; "\x1bP1;2|x\x1b\\";
    "\x1bP>q\x1b\\"; "\x1bPq#0é\u{9c}"; "\x1b_apc\x1b\\"; "\x1b^pm\u{9c}"; "\x1bXsos\x1b\\";
  |]

let ansi_modes = [| 2; 4; 12; 20; 99 |]

let parameter ({ random; out; _ } : Generator.t) ~cols ~rows =
  match Random.below random 7 with
  | 0 -> ()
  | 1 -> add_int out 0
  | 2 -> add_int out (Random.below random (cols + 3))
  | 3 -> add_int out (Random.below random (rows + 3))
  | 4 -> add_int out 999
  | _ -> add_int out (1 + Random.below random 5)

let control ({ random; out; _ } as generator : Generator.t) ~cols ~rows =
  let sequence = Random.pick random finals in
  let is_erase = sequence = "J" || sequence = "?J" in
  (* ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md). *)
  if is_erase then add_string out "\x1b[1G";
  add_string out "\x1b[";
  let prefix_length = if String.length sequence > 1 && sequence.[0] >= '<' && sequence.[0] <= '?' then 1 else 0 in
  add_string out (String.sub sequence 0 prefix_length);
  if is_erase || sequence = "K" || sequence = "?K" || sequence = "g" then add_int out (Random.below random 5)
  else
    for i = 0 to Random.below random 4 - 1 do
      if i > 0 then add_string out ";";
      parameter generator ~cols ~rows
    done;
  add_string out (String.sub sequence prefix_length (String.length sequence - prefix_length))

let rendition ({ random; out; _ } : Generator.t) =
  add_string out "\x1b[";
  for left = Random.below random 5 downto 0 do
    (match Random.below random 8 with
    | 0 -> add_string out (Random.pick random colors)
    | 1 ->
        add_string out "4:";
        add_int out (Random.below random 8)
    | 2 -> add_int out (90 + Random.below random 20)
    | _ -> add_int out (Random.below random 60));
    if left > 0 then add_string out ";"
  done;
  add_string out "m"

let mode ({ random; out; _ } : Generator.t) =
  let is_query = Random.below random 4 = 0 in
  if Random.below random 5 = 0 then begin
    add_string out "\x1b[";
    add_int out (Random.pick random ansi_modes)
  end
  else begin
    add_string out "\x1b[?";
    add_int out (Random.pick random modes);
    if Random.below random 4 = 0 && not is_query then begin
      add_string out ";";
      add_int out (Random.pick random modes)
    end
  end;
  add_string out (if is_query then "$p" else if Random.below random 2 = 0 then "h" else "l")

(** Twenty random sequences, malformed ones and invalid UTF-8 included. *)
let fuzz ({ random; out; _ } as generator : Generator.t) ~cols ~rows =
  let sequence () =
    match Random.below random 16 with
    | 0 | 1 | 2 | 3 | 4 -> control generator ~cols ~rows
    | 5 | 6 -> rendition generator
    | 7 -> add_string out (Random.pick random escapes)
    | 8 -> add_byte out (Random.pick random controls)
    | 9 -> add_string out (Random.pick random strings)
    | 10 -> mode generator
    | 11 -> Generator.repeat (Random.below random 4 + 1) (fun () -> add_byte out (Random.below random 256))
    | 12 -> add_string out (Random.pick random Vocabulary.unicode_words)
    | _ -> Generator.words generator (1 + Random.below random 2)
  in
  Generator.repeat 20 sequence
