(* The words of program.mjs. *)
let texts = Array.map Text.of_string

let verbs =
  texts
    [| "Open"; "Close"; "Toggle"; "New"; "Copy"; "Find in"; "Go to"; "Öffnen"; "切り替え"; "Créer"; "Re-run";
       "Показать" |]

let nouns =
  texts
    [| "File"; "Folder"; "Terminal"; "Settings"; "Color Theme"; "Größe"; "設定"; "Emoji 😀 Picker"; "Git: Commit";
       "user_name"; "C++ Snippet"; "İstanbul Office"; "src/lib.rs"; "Keyboard (All)"; "Café \"Menu\"";
       "Split & Join" |]

let keywords =
  texts
    [| "edit"; "view"; "window"; "version control"; "New File"; "größe"; "設定"; "search_all"; "two-way"; " padded " |]

let headings = texts [| "Files"; "Ansicht"; "ヘルプ"; "Git & More"; "Settings" |]
let typos = Text.of_string "etaoinshrdlu-_ .é"
let no_match_before = Text.of_string "No command matches “"
let no_match_after = Text.of_string "”"
