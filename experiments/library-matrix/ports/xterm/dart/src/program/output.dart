import 'dart:typed_data';

/// The bytes generated so far, as a pty would hold them.
class Output {
  var _bytes = Uint8List(65536);
  int _length = 0;

  int get length => _length;

  Uint8List slice(int start, int end) => Uint8List.sublistView(_bytes, start, end);

  void _reserve(int count) {
    if (_length + count <= _bytes.length) return;
    _bytes = Uint8List(_bytes.length * 2)..setAll(0, _bytes);
  }

  void byte(int value) {
    _reserve(1);
    _bytes[_length++] = value;
  }

  void word(Uint8List word) {
    _reserve(word.length);
    for (var i = 0; i < word.length; i++) {
      _bytes[_length + i] = word[i];
    }
    _length += word.length;
  }

  void ascii(String text) {
    _reserve(text.length);
    for (var i = 0; i < text.length; i++) {
      _bytes[_length + i] = text.codeUnitAt(i);
    }
    _length += text.length;
  }

  void number(int value) {
    if (value >= 10) number(value ~/ 10);
    byte(48 + value % 10);
  }

  /// CSI with one or two numbers and whatever follows them.
  void csi(int value, String end) {
    ascii('\x1b[');
    number(value);
    ascii(end);
  }

  void csi2(int first, int second, String end) {
    ascii('\x1b[');
    number(first);
    byte(59);
    number(second);
    ascii(end);
  }

  void drop(int count) {
    _bytes.setRange(0, _length - count, _bytes, count);
    _length -= count;
  }
}
