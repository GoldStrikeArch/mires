package program

// What the generated output is made of.

var phrases = encode(
	"connection to the database closed by peer", "retry after timeout", "worker finished",
	"loading module from cache", "request queue is empty", "GET /api/v1/items?page=2 200 OK", "POST /healthz 503",
	"index rebuilt for tenant", "session expired", "src/main.rs:42:17", "compiling", "warning: unused variable",
	"node_modules/.bin/esbuild --bundle", "scheduler", "the quick brown fox jumps over the lazy dog", "ok",
	"transaction committed in 12 steps", "flushing segment", "downloading artifacts from the registry", "done",
)

var keys = encode(
	"id", "user", "latency", "bytes", "path", "attempt", "shard", "trace",
)

type logLevel struct {
	color int
	name  []byte
}

var levels = []logLevel{
	{36, []byte("DEBUG")},
	{32, []byte("INFO ")},
	{32, []byte("INFO ")},
	{32, []byte("INFO ")},
	{33, []byte("WARN ")},
	{31, []byte("ERROR")},
}

// unicodeWords has CJK, astral emoji, joiners, variation selectors, flags, and combining marks of
// width 0.
var unicodeWords = encode(
	"日本語", "端末", "エミュレータ", "한국어", "中文字符", "ｗｉｄｅ", "「引用」", "😀", "🚀", "👩\u200d💻", "❤\ufe0f", "🇫🇷", "👍🏽",
	"𠀋𠮷", "cafe\u0301", "n\u0303andu\u0301", "Z\u0351\u036b\u0343algo", "สวัสดี", "हिन्दी",
	"ש\u05b8\u05c1לו\u05b9ם", "العربية", "naïve", "Grüße", "żółw", "привет", "ελληνικά", "→", "✓", "░▒▓█", "│├─┤",
)

func encode(words ...string) [][]byte {
	encoded := make([][]byte, len(words))
	for i, word := range words {
		encoded[i] = []byte(word)
	}
	return encoded
}
