/// The random part of the corpus: any sequence, valid or not.
library;

import 'generator.dart';
import 'vocabulary.dart';

const _finals = [
  '@',
  ' @',
  'A',
  ' A',
  'B',
  'C',
  'D',
  'E',
  'F',
  'G',
  'H',
  'H',
  'I',
  'J',
  '?J',
  'K',
  '?K',
  'L',
  'M',
  'P',
  'S',
  'T',
  'X',
  'Z',
  '`',
  'a',
  'b',
  'c',
  '>c',
  'd',
  'e',
  'f',
  'g',
  'n',
  '?n',
  '!p',
  ' q',
  'r',
  'r',
  's',
  'u',
  't',
  '\'}',
  '\'~',
  '"q',
  'y',
  '=z',
  '#%x',
];

const _colors = [
  '38;5;200',
  '48;5;17',
  '38;2;1;2;3',
  '48;2;250;128;7',
  '38:5:99',
  '48:2::9:8:7',
  '38:2:9:8:7',
  '58:5:130',
  '58:2::1:2:3',
  '58;5;44',
  '38',
  '48;5',
  '38;7',
  '59',
  '39',
  '49',
  '58;2;5',
];

const _modes = [
  1,
  2,
  3,
  6,
  6,
  7,
  9,
  12,
  25,
  45,
  45,
  47,
  66,
  1000,
  1002,
  1003,
  1004,
  1005,
  1006,
  1015,
  1016,
  1047,
  1048,
  1049,
  2004,
  2026,
  8,
  67,
  77,
];

const _controls = [7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127];

final _escapes = encodeAll(const [
  '\x1b7',
  '\x1b8',
  '\x1bD',
  '\x1bE',
  '\x1bH',
  '\x1bM',
  '\x1b=',
  '\x1b>',
  '\x1bc',
  '\x1bn',
  '\x1bo',
  '\x1b|',
  '\x1b}',
  '\x1b~',
  '\x1b%@',
  '\x1b%G',
  '\x1b(0',
  '\x1b(B',
  '\x1b)0',
  '\x1b)A',
  '\x1b*4',
  '\x1b+5',
  '\x1b-C',
  '\x1b.R',
  '\x1b/Q',
  '\x1b(K',
  '\x1b(Y',
  '\x1b(E',
  '\x1b(6',
  '\x1b(Z',
  '\x1b(H',
  '\x1b(7',
  '\x1b(=',
  '\x1b(<',
  '\x1b#8',
  '\x1b#3',
  '\x1b\\',
  '\x1bz',
  '\u{9b}2C',
  '\u{84}',
  '\u{85}',
  '\u{88}',
]);

final _strings = encodeAll(const [
  '\x1b]0;both\x07',
  '\x1b]1;icon\x1b\\',
  '\x1b]2;títle 端\x07',
  '\x1b]2;aborted\x18',
  '\x1b]2\x07',
  '\x1b]7;file://host/dir\x07',
  '\x1b]x;y\x07',
  '\x1b]8;;https://a.test\x07',
  '\x1b]8;id=7;https://b.test/x;y\x07',
  '\x1b]8;k=v:id=;https://c.test\x07',
  '\x1b]8;;\x07',
  '\x1b]8;x;\x07',
  '\x1b]8\x07',
  '\u{9d}2;c1\u{9c}',
  '\x1bP\$qm\x1b\\',
  '\x1bP\$qr\x1b\\',
  '\x1bP\$q"q\x1b\\',
  '\x1bP\$q"p\x1b\\',
  '\x1bP\$q q\x1b\\',
  '\x1bP\$qz\x1b\\',
  '\x1bP\$qr\x18',
  '\x1bP1;2|x\x1b\\',
  '\x1bP>q\x1b\\',
  '\x1bPq#0é\u{9c}',
  '\x1b_apc\x1b\\',
  '\x1b^pm\u{9c}',
  '\x1bXsos\x1b\\',
]);

extension Fuzz on Generator {
  /// Twenty random sequences, malformed ones and invalid UTF-8 included.
  void fuzz(int cols, int rows) {
    for (var i = 0; i < 20; i++) {
      switch (random.below(16)) {
        case < 5:
          _control(cols, rows);
        case 5 || 6:
          _rendition();
        case 7:
          out.word(random.pick(_escapes));
        case 8:
          out.byte(random.pick(_controls));
        case 9:
          out.word(random.pick(_strings));
        case 10:
          _mode();
        case 11:
          for (var n = random.below(4); n >= 0; n--) {
            out.byte(random.below(256));
          }
        case 12:
          out.word(random.pick(unicodeWords));
        default:
          words(1 + random.below(2));
      }
    }
  }

  void _parameter(int cols, int rows) {
    switch (random.below(7)) {
      case 0:
        return;
      case 1:
        out.number(0);
      case 2:
        out.number(random.below(cols + 3));
      case 3:
        out.number(random.below(rows + 3));
      case 4:
        out.number(999);
      default:
        out.number(1 + random.below(5));
    }
  }

  void _control(int cols, int rows) {
    final sequence = random.pick(_finals);
    final erase = sequence == 'J' || sequence == '?J';
    // ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
    if (erase) out.ascii('\x1b[1G');
    out.ascii('\x1b[');
    final first = sequence.codeUnitAt(0);
    final prefixed = first >= 60 && first <= 63 && sequence.length > 1;
    if (prefixed) out.byte(first);
    if (erase || sequence == 'K' || sequence == '?K' || sequence == 'g') {
      out.number(random.below(5));
    } else {
      final count = random.below(4);
      for (var i = 0; i < count; i++) {
        if (i > 0) out.byte(59);
        _parameter(cols, rows);
      }
    }
    out.ascii(prefixed ? sequence.substring(1) : sequence);
  }

  void _rendition() {
    out.ascii('\x1b[');
    for (var count = random.below(5); count >= 0; count--) {
      switch (random.below(8)) {
        case 0:
          out.ascii(random.pick(_colors));
        case 1:
          out.ascii('4:');
          out.number(random.below(8));
        case 2:
          out.number(90 + random.below(20));
        default:
          out.number(random.below(60));
      }
      if (count > 0) out.byte(59);
    }
    out.byte(109);
  }

  void _mode() {
    final query = random.below(4) == 0;
    if (random.below(5) == 0) {
      out.ascii('\x1b[');
      out.number(random.pick(const [2, 4, 12, 20, 99]));
    } else {
      out.ascii('\x1b[?');
      out.number(random.pick(_modes));
      if (random.below(4) == 0 && !query) {
        out.byte(59);
        out.number(random.pick(_modes));
      }
    }
    out.ascii(
      query
          ? r'$p'
          : random.below(2) == 0
          ? 'h'
          : 'l',
    );
  }
}
