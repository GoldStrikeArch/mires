import 'dart:typed_data';

import '../buffer/attributes.dart';
import '../buffer/buffer.dart';
import '../terminal.dart';

/// The terminal under test and the running record of what it did.
class Session {
  Session(BufferOptions options, int cols, int rows, {required this.detail}) {
    terminal = Terminal(options, cols, rows, onReply: _onReply);
  }

  late final Terminal terminal;
  final bool detail;
  int writes = 0;
  int bytes = 0;
  int resizes = 0;
  int replyCount = 0;
  final List<String> replies = [];
  final _cell = Cell();
  int _hash = 17;

  int get hash => _hash.toSigned(32);

  void _onReply(String reply) {
    replyCount++;
    _addText(reply);
    if (detail) replies.add(reply);
  }

  void _add(int value) => _hash = (_hash * 31 + value) & 0xffffffff;

  void _addText(String text) {
    for (var i = 0; i < text.length; i++) {
      _add(text.codeUnitAt(i));
    }
  }

  void writeText(String text) {
    terminal.writeText(text);
    _recordWrite(text.length);
  }

  void writeBytes(Uint8List data) {
    terminal.writeBytes(data);
    _recordWrite(data.length);
  }

  void _recordWrite(int length) {
    writes++;
    bytes += length;
    final input = terminal.input;
    final buffer = input.buffer;
    _add(buffer.x);
    _add(buffer.y);
    _add(buffer.ybase);
    _add(buffer.ydisp);
    _add(buffer.lines.length);
    _add(input.dirtyRows.start);
    _add(input.dirtyRows.end);
  }

  void resize(int cols, int rows) {
    terminal.resize(cols, rows);
    resizes++;
    final buffer = terminal.input.buffer;
    _add(buffer.x);
    _add(buffer.y);
    _addLines(buffer, buffer.ybase, buffer.ybase + terminal.input.service.rows);
  }

  void _addLines(Buffer buffer, int start, int end) {
    for (var y = start; y < end; y++) {
      // Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
      if (y >= buffer.lines.length) {
        _add(-1);
        continue;
      }
      final line = buffer.lines[y]!;
      _add(line.isWrapped ? 1 : 0);
      _add(line.length);
      for (var x = 0; x < line.length; x++) {
        final cell = line.loadCell(x, _cell);
        _add(cell.content);
        _add(cell.fg);
        _add(cell.bg);
        if (cell.isCombined) _addText(cell.combined);
        if (cell.hasExtended) {
          _add(cell.extended.packed);
          _add(cell.extended.urlId);
        }
      }
    }
  }

  void _addBuffer(Buffer buffer) {
    _add(buffer.x);
    _add(buffer.y);
    _add(buffer.ybase);
    _add(buffer.ydisp);
    _add(buffer.scrollTop);
    _add(buffer.scrollBottom);
    _add(buffer.saved.x);
    _add(buffer.saved.y);
    for (var x = 0; x < terminal.input.service.cols; x++) {
      _add(buffer.tabs.contains(x) ? 1 : 0);
    }
    _add(buffer.markers.length);
    _add(buffer.lines.length);
    _addLines(buffer, 0, buffer.lines.length);
  }

  /// Adds everything that is left to compare.
  void finish() {
    final input = terminal.input;
    _addBuffer(input.service.buffers.normal);
    _addBuffer(input.service.buffers.alternate);
    _add(input.attributes.fg);
    _add(input.attributes.bg);
    for (final link in input.links.links) {
      _add(link.id);
      _addText(link.uri);
      for (final marker in link.lines) {
        _add(marker.line);
      }
    }
  }
}
