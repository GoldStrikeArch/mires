package xterm.program

import java.nio.charset.StandardCharsets.UTF_8

/** What the generated output is made of, encoded once. */
object Vocabulary:
  def encode(words: String*): IndexedSeq[Array[Byte]] = words.map(_.getBytes(UTF_8)).toIndexedSeq

  val phrases: IndexedSeq[Array[Byte]] = encode(
    "connection to the database closed by peer", "retry after timeout", "worker finished",
    "loading module from cache", "request queue is empty", "GET /api/v1/items?page=2 200 OK", "POST /healthz 503",
    "index rebuilt for tenant", "session expired", "src/main.rs:42:17", "compiling", "warning: unused variable",
    "node_modules/.bin/esbuild --bundle", "scheduler", "the quick brown fox jumps over the lazy dog", "ok",
    "transaction committed in 12 steps", "flushing segment", "downloading artifacts from the registry", "done"
  )

  val keys: IndexedSeq[Array[Byte]] = encode(
    "id", "user", "latency", "bytes", "path", "attempt", "shard", "trace"
  )

  final case class LogLevel(color: Int, name: Array[Byte])

  val levels: IndexedSeq[LogLevel] =
    for (color, name) <- IndexedSeq(36 -> "DEBUG", 32 -> "INFO ", 32 -> "INFO ", 32 -> "INFO ", 33 -> "WARN ", 31 -> "ERROR")
    yield LogLevel(color, name.getBytes(UTF_8))

  /** CJK, astral emoji, joiners, variation selectors, flags, and combining marks of width 0. */
  val unicodeWords: IndexedSeq[Array[Byte]] = encode(
    "日本語", "端末", "エミュレータ", "한국어", "中文字符", "ｗｉｄｅ", "「引用」", "😀", "🚀", "👩\u200d💻", "❤\ufe0f", "🇫🇷", "👍🏽",
    "𠀋𠮷", "cafe\u0301", "n\u0303andu\u0301", "Z\u0351\u036b\u0343algo", "สวัสดี", "हिन्दी",
    "ש\u05b8\u05c1לו\u05b9ם", "العربية", "naïve", "Grüße", "żółw", "привет", "ελληνικά", "→", "✓", "░▒▓█", "│├─┤"
  )
