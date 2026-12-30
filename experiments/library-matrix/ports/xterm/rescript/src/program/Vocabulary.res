// What the generated output is made of, encoded once.

type textEncoder
@new external makeTextEncoder: unit => textEncoder = "TextEncoder"
@send external encodeText: (textEncoder, string) => Uint8Array.t = "encode"

let encoder = makeTextEncoder()

let encode = words => words->Array.map(word => encoder->encodeText(word))

let phrases = encode([
  "connection to the database closed by peer",
  "retry after timeout",
  "worker finished",
  "loading module from cache",
  "request queue is empty",
  "GET /api/v1/items?page=2 200 OK",
  "POST /healthz 503",
  "index rebuilt for tenant",
  "session expired",
  "src/main.rs:42:17",
  "compiling",
  "warning: unused variable",
  "node_modules/.bin/esbuild --bundle",
  "scheduler",
  "the quick brown fox jumps over the lazy dog",
  "ok",
  "transaction committed in 12 steps",
  "flushing segment",
  "downloading artifacts from the registry",
  "done",
])

let keys = encode(["id", "user", "latency", "bytes", "path", "attempt", "shard", "trace"])

type logLevel = {color: int, name: Uint8Array.t}

let level = (color, name) => {color, name: encoder->encodeText(name)}

let levels = [
  level(36, "DEBUG"),
  level(32, "INFO "),
  level(32, "INFO "),
  level(32, "INFO "),
  level(33, "WARN "),
  level(31, "ERROR"),
]

// CJK, astral emoji, joiners, variation selectors, flags, and combining marks of width 0.
let unicodeWords = encode([
  "日本語",
  "端末",
  "エミュレータ",
  "한국어",
  "中文字符",
  "ｗｉｄｅ",
  "「引用」",
  "😀",
  "🚀",
  "👩\u200d💻",
  "❤\ufe0f",
  "🇫🇷",
  "👍🏽",
  "𠀋𠮷",
  "cafe\u0301",
  "n\u0303andu\u0301",
  "Z\u0351\u036b\u0343algo",
  "สวัสดี",
  "हिन्दी",
  "ש\u05b8\u05c1לו\u05b9ם",
  "العربية",
  "naïve",
  "Grüße",
  "żółw",
  "привет",
  "ελληνικά",
  "→",
  "✓",
  "░▒▓█",
  "│├─┤",
])
