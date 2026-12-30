import 'dart:math' show max;

import 'output.dart';
import 'random.dart';
import 'vocabulary.dart';

/// Realistic terminal output, one operation at a time.
class Generator {
  Generator(int seed) : random = Random(seed);

  final Random random;
  final out = Output();
  bool _fullScreen = false;

  void words(int count) {
    for (var i = 0; i < count; i++) {
      if (i > 0) out.byte(32);
      out.word(random.pick(phrases));
    }
  }

  /// Leaves the alternate screen before anything that belongs to the shell.
  void _shell() {
    if (!_fullScreen) return;
    _fullScreen = false;
    out.ascii('\x1b[?25h\x1b[?1049l\x1b[23;0;0t\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?1l\x1b>');
  }

  /// Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line.
  void log() {
    _shell();
    for (var line = 0; line < 8; line++) {
      _logLine();
    }
  }

  void _logLine() {
    out.ascii('\x1b[90m2026-01-');
    out.number(10 + random.below(20));
    out.byte(84);
    out.number(10 + random.below(14));
    out.byte(58);
    out.number(10 + random.below(50));
    out.ascii('Z\x1b[39m ');
    final (:color, :name) = random.pick(levels);
    out.ascii('\x1b[1;');
    out.number(color);
    out.byte(109);
    out.word(name);
    out.ascii('\x1b[0m ');
    out.csi2(38, 5, ';');
    out.number(random.below(256));
    out.byte(109);
    out.word(random.pick(phrases));
    out.ascii('\x1b[m ');
    words(1 + random.below(4));
    switch (random.below(8)) {
      case 0:
        out.ascii(' \x1b]8;id=');
        out.number(random.below(20));
        out.ascii(';https://example.test/');
        out.word(random.pick(phrases));
        out.ascii('\x1b\\\x1b[4mopen\x1b[24m\x1b]8;;\x1b\\');
      case 1:
        for (var done = 0; done < 3; done++) {
          out.ascii('\r\x1b[K\x1b[32m[');
          out.csi(1 + random.below(20), 'C');
          out.ascii('] ');
          out.number(random.below(100));
          out.ascii('%\x1b[0m');
        }
      default:
        for (var pair = random.below(3); pair > 0; pair--) {
          out.ascii(' \x1b[3;38;2;');
          out.number(random.below(256));
          out.byte(59);
          out.number(random.below(256));
          out.byte(59);
          out.number(random.below(256));
          out.byte(109);
          out.word(random.pick(keys));
          out.ascii('\x1b[23;39m=');
          out.number(random.below(100000));
        }
    }
    out.ascii('\r\n');
  }

  /// One frame of a full-screen program: borders in the line-drawing charset, cursor addressing,
  /// repeated characters, a scroll region, inserted and deleted lines and characters.
  void frame(int cols, int rows) {
    if (!_fullScreen) {
      _fullScreen = true;
      out.ascii('\x1b[?1049h\x1b[22;0;0t\x1b[?1h\x1b=\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b]2;');
      out.word(random.pick(phrases));
      out.ascii(' - monitor\x07');
    }
    out.ascii('\x1b[?2026h\x1b[?25l\x1b[H\x1b[7m ');
    words(2);
    out.ascii('\x1b[K\x1b[0m\x1b[2;1H\x1b(0lq');
    out.csi(max(cols - 3, 1), 'bk\x1b(B');
    for (var row = 3; row < rows - 1; row++) {
      _tableRow(row, cols);
    }
    if (rows > 6) {
      out.csi2(4, rows - 2, 'r');
      out.csi2(rows - 2, 2, 'H\n');
      words(1);
      out.csi2(5, 3, 'H');
      out.csi(1 + random.below(2), 'M');
      out.csi(1 + random.below(2), 'L');
      words(1);
      out.ascii('\x1b[4;1H\x1bM\x1b[r');
    }
    out.csi2(max(rows - 1, 1), 1, 'H\x1b7');
    words(1);
    out.ascii('\x1b8\x1b[4h> \x1b[4l');
    out.csi(1 + random.below(4), '@');
    out.csi(1 + random.below(4), 'P');
    out.csi2(rows, 1, 'H\x1b[48;2;');
    out.number(random.below(256));
    out.ascii(';40;80;97m\t');
    words(1);
    out.ascii('\x1b[K\x1b[m\x1b[?2026l');
  }

  void _tableRow(int row, int cols) {
    out.csi2(row, 1, 'H\x1b(0x\x1b(B');
    out.csi2(38, 5, ';');
    out.number(random.below(256));
    out.byte(109);
    out.number(1000 + random.below(60000));
    out.ascii('\x1b[39m');
    out.csi(12, 'G');
    out.word(random.pick(phrases));
    out.csi(4, 'X');
    out.csi(2 + random.below(6), 'C');
    out.csi2(48, 5, ';');
    out.number(16 + random.below(216));
    out.ascii('m ');
    out.csi(1 + random.below(12), 'b\x1b[49m ');
    words(1 + random.below(2));
    out.ascii('\x1b[K');
    out.csi2(row, cols, 'H\x1b(0x\x1b(B');
  }

  /// Three lines of mixed scripts with extended underline attributes.
  void unicode() {
    _shell();
    for (var line = 0; line < 3; line++) {
      switch (random.below(4)) {
        case 0:
          out.csi(4, ':3;58:5:');
          out.number(random.below(256));
          out.byte(109);
        case 1:
          out.ascii('\x1b[9;53;58:2::');
          out.number(random.below(256));
          out.ascii(':20:30m');
      }
      for (var count = 6 + random.below(20); count > 0; count--) {
        out.word(random.pick(unicodeWords));
        if (random.below(3) > 0) out.byte(32);
      }
      out.ascii('\x1b[0m\r\n');
    }
  }

  /// One logical line that wraps over many rows, plain or with wide characters.
  void long() {
    _shell();
    final wide = random.below(3) == 0;
    for (var count = 10 + random.below(40); count > 0; count--) {
      out.word(random.pick(wide && random.below(4) == 0 ? unicodeWords : phrases));
      out.byte(32);
    }
    out.ascii('\r\n');
  }
}
