import 'dart:math';
import 'dart:typed_data';

import 'buffer/buffer.dart';
import 'buffer/links.dart';
import 'input/decoders.dart';
import 'input/input_handler.dart';

/// Code points decoded and parsed at a time.
const _maxParseBufferLength = 131072;

const _minimumCols = 2;
const _minimumRows = 1;

/// The terminal core: bytes in, a grid of cells out.
class Terminal {
  Terminal(BufferOptions options, int cols, int rows, {required void Function(String reply) onReply})
    : input = InputHandler(options, LinkService(), max(cols, _minimumCols), max(rows, _minimumRows), onReply);

  final InputHandler input;
  final _utf16 = Utf16Decoder();
  final _utf8 = Utf8Decoder();
  var _parseBuffer = Uint32List(4096);

  void writeText(String data) => _write(data.length, (start, end) => _utf16.decode(data, start, end, _parseBuffer));

  void writeBytes(Uint8List data) => _write(
    data.length,
    (start, end) =>
        _utf8.decode(end - start == data.length ? data : Uint8List.sublistView(data, start, end), _parseBuffer),
  );

  void _write(int length, int Function(int start, int end) decode) {
    final needed = min(length, _maxParseBufferLength);
    if (_parseBuffer.length < needed) _parseBuffer = Uint32List(needed);
    input.dirtyRows.clear(input.buffer.y);
    for (var start = 0; start < length; start += _maxParseBufferLength) {
      final size = decode(start, min(start + _maxParseBufferLength, length));
      input.parser.parse(_parseBuffer, size);
    }
  }

  void resize(int cols, int rows) {
    final service = input.service;
    if (cols == service.cols && rows == service.rows) return;
    service.resize(max(cols, _minimumCols), max(rows, _minimumRows));
  }
}
