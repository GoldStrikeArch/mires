import 'dart:math';

import '../buffer/attributes.dart';
import '../buffer/buffer_line.dart';
import '../parser/params.dart';
import 'input_handler.dart';

/// Erasing, inserting, deleting and scrolling of cells and lines.
extension EditingHandlers on InputHandler {
  void _eraseInLine(int y, int start, int end, {bool clearWrap = false, required bool respectProtect}) {
    final line = buffer.lines[buffer.ybase + y];
    if (line == null) return;
    line.replaceCells(start, end, eraseCell, respectProtect: respectProtect);
    if (clearWrap) line.isWrapped = false;
  }

  void _resetLine(int y, bool respectProtect) {
    final line = buffer.lines[buffer.ybase + y];
    if (line == null) return;
    line.fill(eraseCell, respectProtect: respectProtect);
    buffer.markers.clearLine(buffer.ybase + y);
    line.isWrapped = false;
  }

  bool eraseInDisplay(Params params, {bool respectProtect = false}) {
    final cols = service.cols;
    final rows = service.rows;
    restrictCursor(cols);
    final x = buffer.x;
    final y = buffer.y;
    switch (params[0]) {
      case 0:
        dirtyRows.mark(y);
        _eraseInLine(y, x, cols, clearWrap: x == 0, respectProtect: respectProtect);
        for (var row = y + 1; row < rows; row++) {
          _resetLine(row, respectProtect);
        }
        dirtyRows.mark(rows);
      case 1:
        dirtyRows.mark(y);
        _eraseInLine(y, 0, x + 1, clearWrap: true, respectProtect: respectProtect);
        // The original leaves out the scrollback here and changes line y + 1 of it.
        if (x + 1 >= cols) buffer.lines[y + 1]!.isWrapped = false;
        for (var row = y - 1; row >= 0; row--) {
          _resetLine(row, respectProtect);
        }
        dirtyRows.mark(0);
      case 2:
        dirtyRows.mark(rows - 1);
        for (var row = rows - 1; row >= 0; row--) {
          _resetLine(row, respectProtect);
        }
        dirtyRows.mark(0);
      case 3:
        final scrollback = buffer.lines.length - rows;
        if (scrollback > 0) {
          buffer.lines.trimStart(scrollback);
          buffer.ybase = max(buffer.ybase - scrollback, 0);
          buffer.ydisp = max(buffer.ydisp - scrollback, 0);
        }
    }
    return true;
  }

  bool eraseInLine(Params params, {bool respectProtect = false}) {
    final cols = service.cols;
    restrictCursor(cols);
    final x = buffer.x;
    final y = buffer.y;
    switch (params[0]) {
      case 0:
        _eraseInLine(y, x, cols, clearWrap: x == 0, respectProtect: respectProtect);
      case 1:
        _eraseInLine(y, 0, x + 1, respectProtect: respectProtect);
      case 2:
        _eraseInLine(y, 0, cols, clearWrap: true, respectProtect: respectProtect);
    }
    markCursorRow();
    return true;
  }

  /// Changes the cursor's line, starting at the cursor.
  bool _editLine(void Function(BufferLine line, int x) edit) {
    restrictCursor();
    final line = buffer.lines[buffer.row];
    if (line == null) return true;
    edit(line, buffer.x);
    markCursorRow();
    return true;
  }

  bool insertChars(Params params) => _editLine((line, x) => line.insertCells(x, params.count, eraseCell));
  bool deleteChars(Params params) => _editLine((line, x) => line.deleteCells(x, params.count, eraseCell));
  bool eraseChars(Params params) => _editLine((line, x) => line.replaceCells(x, x + params.count, eraseCell));

  bool get _isOutsideScrollRegion => buffer.y > buffer.scrollBottom || buffer.y < buffer.scrollTop;

  /// Repeatedly takes one line out and puts a blank one in elsewhere.
  void _rotateLines(int count, {required int from, required int to, required Attributes attributes}) {
    final buffer = this.buffer;
    for (var i = 0; i < count; i++) {
      buffer.lines.removeAt(buffer.ybase + from);
      buffer.lines.insert(buffer.ybase + to, buffer.blankLine(attributes));
    }
  }

  bool insertLines(Params params) {
    restrictCursor();
    if (_isOutsideScrollRegion) return true;
    _rotateLines(params.count, from: buffer.scrollBottom, to: buffer.y, attributes: eraseAttributes);
    dirtyRows.markRange(buffer.y, buffer.scrollBottom);
    buffer.x = 0;
    return true;
  }

  bool deleteLines(Params params) {
    restrictCursor();
    if (_isOutsideScrollRegion) return true;
    _rotateLines(params.count, from: buffer.y, to: buffer.scrollBottom, attributes: eraseAttributes);
    dirtyRows.markRange(buffer.y, buffer.scrollBottom);
    buffer.x = 0;
    return true;
  }

  bool scrollUp(Params params) {
    _rotateLines(params.count, from: buffer.scrollTop, to: buffer.scrollBottom, attributes: eraseAttributes);
    markScrollRegion();
    return true;
  }

  bool scrollDown(Params params) {
    _rotateLines(params.count, from: buffer.scrollBottom, to: buffer.scrollTop, attributes: Attributes());
    markScrollRegion();
    return true;
  }

  /// Changes every line of the scroll region if the cursor is inside of it.
  bool _editRegion(void Function(BufferLine line) edit) {
    if (_isOutsideScrollRegion) return true;
    for (var y = buffer.scrollTop; y <= buffer.scrollBottom; y++) {
      final line = buffer.lines[buffer.ybase + y]!;
      edit(line);
      line.isWrapped = false;
    }
    markScrollRegion();
    return true;
  }

  bool scrollLeft(Params params) => _editRegion((line) => line.deleteCells(0, params.count, eraseCell));
  bool scrollRight(Params params) => _editRegion((line) => line.insertCells(0, params.count, eraseCell));
  bool insertColumns(Params params) => _editRegion((line) => line.insertCells(buffer.x, params.count, eraseCell));
  bool deleteColumns(Params params) => _editRegion((line) => line.deleteCells(buffer.x, params.count, eraseCell));

  /// DECSCA.
  bool selectProtected(Params params) {
    switch (params[0]) {
      case 1:
        attributes.bg |= BgFlags.protected;
      case 0 || 2:
        attributes.bg &= ~BgFlags.protected;
    }
    return true;
  }

  /// DECALN: fills the screen with E.
  void screenAlignmentPattern() {
    final cell = Cell.of(0x45, Attributes(fg: attributes.fg, bg: attributes.bg));
    setCursor(0, 0);
    for (var offset = 0; offset < service.rows; offset++) {
      final line = buffer.lines[buffer.row + offset];
      if (line == null) continue;
      line.fill(cell);
      line.isWrapped = false;
    }
    dirtyRows.markRange(0, service.rows - 1);
    setCursor(0, 0);
  }
}
