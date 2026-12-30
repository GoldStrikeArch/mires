/// Incremental decoders from UTF-16 and UTF-8 chunks to code points. Both keep a character that is
/// cut at the end of a chunk and drop byte order marks.
library;

import 'dart:typed_data';

const _byteOrderMark = 0xfeff;

/// Unpaired surrogates pass through.
class Utf16Decoder {
  int _interim = 0;

  static bool _isHigh(int unit) => 0xd800 <= unit && unit <= 0xdbff;
  static bool _isLow(int unit) => 0xdc00 <= unit && unit <= 0xdfff;
  static int _join(int high, int low) => (high - 0xd800) * 0x400 + low - 0xdc00 + 0x10000;

  /// Returns the number of code points written to [target].
  int decode(String input, int start, int end, Uint32List target) {
    if (start == end) return 0;
    var size = 0;
    if (_interim != 0) {
      final second = input.codeUnitAt(start++);
      if (_isLow(second)) {
        target[size++] = _join(_interim, second);
      } else {
        target[size++] = _interim;
        target[size++] = second;
      }
      _interim = 0;
    }
    for (var i = start; i < end; i++) {
      final code = input.codeUnitAt(i);
      if (_isHigh(code)) {
        if (++i >= end) {
          _interim = code;
          return size;
        }
        final second = input.codeUnitAt(i);
        if (_isLow(second)) {
          target[size++] = _join(code, second);
        } else {
          target[size++] = code;
          target[size++] = second;
        }
      } else if (code != _byteOrderMark) {
        target[size++] = code;
      }
    }
    return size;
  }
}

/// Malformed sequences are skipped.
class Utf8Decoder {
  final _interim = Uint8List(3);

  static bool _isContinuation(int byte) => byte & 0xc0 == 0x80;

  /// The length of a sequence by its first byte; 4 for anything that is not 2 or 3.
  static int _lengthOf(int byte) {
    if (byte & 0xe0 == 0xc0) return 2;
    return byte & 0xf0 == 0xe0 ? 3 : 4;
  }

  /// Whether a sequence of [length] bytes may encode the code point.
  static bool _isValid(int codepoint, int length) => switch (length) {
    2 => codepoint >= 0x80,
    3 => codepoint >= 0x800 && !(codepoint >= 0xd800 && codepoint <= 0xdfff) && codepoint != _byteOrderMark,
    _ => codepoint >= 0x10000 && codepoint <= 0x10ffff,
  };

  /// Returns the number of code points written to [target].
  int decode(Uint8List input, Uint32List target) {
    final length = input.length;
    if (length == 0) return 0;
    var size = 0;
    var i = 0;

    if (_interim[0] != 0) {
      final type = _lengthOf(_interim[0]);
      var codepoint = _interim[0] & const [0x1f, 0x0f, 0x07][type - 2];
      // The original looks for the end of the kept bytes by their payload, so it also stops at a
      // continuation byte 0x80 and then expects one byte too many.
      var position = 1;
      while (position < 3 && _interim[position] & 0x3f != 0) {
        codepoint = codepoint << 6 | _interim[position++] & 0x3f;
      }
      final missing = type - position;
      var discard = false;
      while (i < missing) {
        if (i >= length) return 0;
        final byte = input[i];
        if (!_isContinuation(byte)) {
          discard = true;
          break;
        }
        i++;
        if (position < 3) _interim[position] = byte;
        position++;
        codepoint = codepoint << 6 | byte & 0x3f;
      }
      if (!discard) {
        if (_isValid(codepoint, type)) {
          target[size++] = codepoint;
        } else if (type == 2) {
          i--;
        }
      }
      _interim.fillRange(0, 3, 0);
    }

    final fourStop = length - 4;
    while (i < length) {
      // ASCII, four at a time.
      while (i < fourStop && (input[i] | input[i + 1] | input[i + 2] | input[i + 3]) & 0x80 == 0) {
        target[size++] = input[i];
        target[size++] = input[i + 1];
        target[size++] = input[i + 2];
        target[size++] = input[i + 3];
        i += 4;
      }
      final first = input[i++];
      if (first < 0x80) {
        target[size++] = first;
        continue;
      }
      if (first < 0xc0 || first >= 0xf8) continue;
      final expected = _lengthOf(first);
      final start = i - 1;
      var codepoint = first & (0x7f >> expected);
      while (i - start < expected) {
        if (i >= length) {
          _interim.setRange(0, i - start, input, start);
          return size;
        }
        if (!_isContinuation(input[i])) break;
        codepoint = codepoint << 6 | input[i++] & 0x3f;
      }
      if (i - start < expected) continue;
      if (_isValid(codepoint, expected)) {
        target[size++] = codepoint;
      } else if (expected == 2) {
        i--;
      }
    }
    return size;
  }
}
