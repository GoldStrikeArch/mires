(* The words of program.mjs. Only [{js|…|js}] literals can hold other characters than ASCII. *)
let verbs =
  [| "Open"; "Close"; "Toggle"; "New"; "Copy"; "Find in"; "Go to"; {js|Öffnen|js}; {js|切り替え|js}; {js|Créer|js};
     "Re-run"; {js|Показать|js} |]

let nouns =
  [| "File"; "Folder"; "Terminal"; "Settings"; "Color Theme"; {js|Größe|js}; {js|設定|js}; {js|Emoji 😀 Picker|js};
     "Git: Commit"; "user_name"; "C++ Snippet"; {js|İstanbul Office|js}; "src/lib.rs"; "Keyboard (All)";
     {js|Café "Menu"|js}; "Split & Join" |]

let keywords =
  [| "edit"; "view"; "window"; "version control"; "New File"; {js|größe|js}; {js|設定|js}; "search_all"; "two-way";
     " padded " |]

let headings = [| "Files"; "Ansicht"; {js|ヘルプ|js}; "Git & More"; "Settings" |]
let typos = {js|etaoinshrdlu-_ .é|js}
let no_match_before = {js|No command matches “|js}
let no_match_after = {js|”|js}
