(* What the generated output is made of. OCaml strings hold its UTF-8 bytes. *)

let phrases =
  [|
    "connection to the database closed by peer"; "retry after timeout"; "worker finished";
    "loading module from cache"; "request queue is empty"; "GET /api/v1/items?page=2 200 OK";
    "POST /healthz 503"; "index rebuilt for tenant"; "session expired"; "src/main.rs:42:17"; "compiling";
    "warning: unused variable"; "node_modules/.bin/esbuild --bundle"; "scheduler";
    "the quick brown fox jumps over the lazy dog"; "ok"; "transaction committed in 12 steps"; "flushing segment";
    "downloading artifacts from the registry"; "done";
  |]

let keys =
  [|
    "id"; "user"; "latency"; "bytes"; "path"; "attempt"; "shard"; "trace";
  |]

(** Name and colour. *)
let levels =
  [| ("DEBUG", 36); ("INFO ", 32); ("INFO ", 32); ("INFO ", 32); ("WARN ", 33); ("ERROR", 31) |]

(** CJK, astral emoji, joiners, variation selectors, flags, and combining marks of width 0. *)
let unicode_words =
  [|
    "日本語"; "端末"; "エミュレータ"; "한국어"; "中文字符"; "ｗｉｄｅ"; "「引用」"; "😀"; "🚀"; "👩\u{200d}💻"; "❤\u{fe0f}";
    "🇫🇷"; "👍🏽"; "𠀋𠮷"; "cafe\u{301}"; "n\u{303}andu\u{301}"; "Z\u{351}\u{36b}\u{343}algo"; "สวัสดี";
    "हिन्दी"; "ש\u{5b8}\u{5c1}לו\u{5b9}ם"; "العربية"; "naïve"; "Grüße"; "żółw"; "привет"; "ελληνικά"; "→";
    "✓"; "░▒▓█"; "│├─┤";
  |]
