module Program.Vocabulary exposing (levels, phrases, keys, unicodeWords)

{-| What the generated output is made of, encoded once.
-}

import Array exposing (Array)
import Program.Bytes exposing (Bytes, encode)


phrases : Array Bytes
phrases =
    encodeAll phraseTexts


keys : Array Bytes
keys =
    encodeAll keyTexts


unicodeWords : Array Bytes
unicodeWords =
    encodeAll unicodeTexts


encodeAll : List String -> Array Bytes
encodeAll texts =
    Array.fromList (List.map encode texts)


levels : Array { name : String, color : Int }
levels =
    Array.fromList
        [ { name = "DEBUG", color = 36 }
        , { name = "INFO ", color = 32 }
        , { name = "INFO ", color = 32 }
        , { name = "INFO ", color = 32 }
        , { name = "WARN ", color = 33 }
        , { name = "ERROR", color = 31 }
        ]


phraseTexts : List String
phraseTexts =
    [ "connection to the database closed by peer"
    , "retry after timeout"
    , "worker finished"
    , "loading module from cache"
    , "request queue is empty"
    , "GET /api/v1/items?page=2 200 OK"
    , "POST /healthz 503"
    , "index rebuilt for tenant"
    , "session expired"
    , "src/main.rs:42:17"
    , "compiling"
    , "warning: unused variable"
    , "node_modules/.bin/esbuild --bundle"
    , "scheduler"
    , "the quick brown fox jumps over the lazy dog"
    , "ok"
    , "transaction committed in 12 steps"
    , "flushing segment"
    , "downloading artifacts from the registry"
    , "done"
    ]


keyTexts : List String
keyTexts =
    [ "id"
    , "user"
    , "latency"
    , "bytes"
    , "path"
    , "attempt"
    , "shard"
    , "trace"
    ]


{-| CJK, astral emoji, joiners, variation selectors, flags, and combining marks of width 0.
-}
unicodeTexts : List String
unicodeTexts =
    [ "日本語"
    , "端末"
    , "エミュレータ"
    , "한국어"
    , "中文字符"
    , "ｗｉｄｅ"
    , "「引用」"
    , "😀"
    , "🚀"
    , "👩\u{200D}💻"
    , "❤\u{FE0F}"
    , "🇫🇷"
    , "👍🏽"
    , "𠀋𠮷"
    , "cafe\u{0301}"
    , "n\u{0303}andu\u{0301}"
    , "Z\u{0351}\u{036B}\u{0343}algo"
    , "สวัสดี"
    , "हिन्दी"
    , "ש\u{05B8}\u{05C1}לו\u{05B9}ם"
    , "العربية"
    , "naïve"
    , "Grüße"
    , "żółw"
    , "привет"
    , "ελληνικά"
    , "→"
    , "✓"
    , "░▒▓█"
    , "│├─┤"
    ]
