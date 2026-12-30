/// What the generated output is made of, encoded once.
library;

import 'dart:convert';
import 'dart:typed_data';

List<Uint8List> encodeAll(List<String> words) => [for (final word in words) utf8.encode(word)];

final phrases = encodeAll(const [
  'connection to the database closed by peer',
  'retry after timeout',
  'worker finished',
  'loading module from cache',
  'request queue is empty',
  'GET /api/v1/items?page=2 200 OK',
  'POST /healthz 503',
  'index rebuilt for tenant',
  'session expired',
  'src/main.rs:42:17',
  'compiling',
  'warning: unused variable',
  'node_modules/.bin/esbuild --bundle',
  'scheduler',
  'the quick brown fox jumps over the lazy dog',
  'ok',
  'transaction committed in 12 steps',
  'flushing segment',
  'downloading artifacts from the registry',
  'done',
]);

final keys = encodeAll(const ['id', 'user', 'latency', 'bytes', 'path', 'attempt', 'shard', 'trace']);

/// Colour and name of the log levels.
final levels = [
  for (final (color, name) in const [
    (36, 'DEBUG'),
    (32, 'INFO '),
    (32, 'INFO '),
    (32, 'INFO '),
    (33, 'WARN '),
    (31, 'ERROR'),
  ])
    (color: color, name: utf8.encode(name)),
];

/// CJK, astral emoji, joiners, variation selectors, flags, and combining marks of width 0.
final unicodeWords = encodeAll(const [
  '日本語',
  '端末',
  'エミュレータ',
  '한국어',
  '中文字符',
  'ｗｉｄｅ',
  '「引用」',
  '😀',
  '🚀',
  '👩\u{200d}💻',
  '❤\u{fe0f}',
  '🇫🇷',
  '👍🏽',
  '𠀋𠮷',
  'cafe\u{301}',
  'n\u{303}andu\u{301}',
  'Z\u{351}\u{36b}\u{343}algo',
  'สวัสดี',
  'हिन्दी',
  'ש\u{5b8}\u{5c1}לו\u{5b9}ם',
  'العربية',
  'naïve',
  'Grüße',
  'żółw',
  'привет',
  'ελληνικά',
  '→',
  '✓',
  '░▒▓█',
  '│├─┤',
]);
