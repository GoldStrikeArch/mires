import 'dart:math';

import '../buffer/buffer.dart';
import '../parser/params.dart';
import 'input_handler.dart';

/// Cursor movement, tab stops, line feeds and what DECSC keeps.
extension CursorHandlers on InputHandler {
  void lineFeed() {
    markCursorRow();
    if (convertEol) buffer.x = 0;
    buffer.y++;
    if (buffer.y == buffer.scrollBottom + 1) {
      buffer.y--;
      scroll();
    } else if (buffer.y >= service.rows) {
      buffer.y = service.rows - 1;
    } else {
      buffer.cursorLine.isWrapped = false;
    }
    if (buffer.x >= service.cols) buffer.x--;
    markCursorRow();
  }

  void carriageReturn() => buffer.x = 0;

  void backspace() {
    if (!modes.reverseWraparound) {
      restrictCursor();
      if (buffer.x > 0) buffer.x--;
      return;
    }
    restrictCursor(service.cols);
    if (buffer.x > 0) {
      buffer.x--;
    } else if (buffer.y > buffer.scrollTop && buffer.y <= buffer.scrollBottom && buffer.cursorLine.isWrapped) {
      buffer.cursorLine.isWrapped = false;
      buffer.y--;
      buffer.x = service.cols - 1;
      // A wide character that did not fit leaves an empty last cell.
      final line = buffer.cursorLine;
      if (line.hasWidth(buffer.x) && !line.hasContent(buffer.x)) buffer.x--;
    }
    restrictCursor();
  }

  void tab() {
    if (buffer.x < service.cols) buffer.x = buffer.nextStop(buffer.x);
  }

  void index() {
    restrictCursor();
    buffer.y++;
    if (buffer.y == buffer.scrollBottom + 1) {
      buffer.y--;
      scroll();
    } else if (buffer.y >= service.rows) {
      buffer.y = service.rows - 1;
    }
    restrictCursor();
  }

  void nextLine() {
    buffer.x = 0;
    index();
  }

  void reverseIndex() {
    restrictCursor();
    if (buffer.y == buffer.scrollTop) {
      buffer.lines.shiftUp(buffer.row, buffer.scrollBottom - buffer.scrollTop);
      buffer.lines[buffer.row] = buffer.blankLine(eraseAttributes);
      markScrollRegion();
    } else {
      buffer.y--;
      restrictCursor();
    }
  }

  void tabSet() => buffer.tabs.add(buffer.x);

  bool tabClear(Params params) {
    switch (params[0]) {
      case 0:
        buffer.tabs.remove(buffer.x);
      case 3:
        buffer.tabs = {};
    }
    return true;
  }

  bool cursorForwardTab(Params params) {
    if (buffer.x >= service.cols) return true;
    for (var i = params.count; i > 0; i--) {
      buffer.x = buffer.nextStop(buffer.x);
    }
    return true;
  }

  bool cursorBackwardTab(Params params) {
    if (buffer.x >= service.cols) return true;
    for (var i = params.count; i > 0; i--) {
      buffer.x = buffer.previousStop(buffer.x);
    }
    return true;
  }

  bool cursorUp(Params params) {
    final toTop = buffer.y - buffer.scrollTop;
    moveCursor(0, -(toTop >= 0 ? min(toTop, params.count) : params.count));
    return true;
  }

  bool cursorDown(Params params) {
    final toBottom = buffer.scrollBottom - buffer.y;
    moveCursor(0, toBottom >= 0 ? min(toBottom, params.count) : params.count);
    return true;
  }

  bool cursorForward(Params params) {
    moveCursor(params.count, 0);
    return true;
  }

  bool cursorBackward(Params params) {
    moveCursor(-params.count, 0);
    return true;
  }

  bool cursorNextLine(Params params) {
    cursorDown(params);
    buffer.x = 0;
    return true;
  }

  bool cursorPrecedingLine(Params params) {
    cursorUp(params);
    buffer.x = 0;
    return true;
  }

  bool cursorCharAbsolute(Params params) {
    setCursor(params.count - 1, buffer.y);
    return true;
  }

  bool cursorPosition(Params params) {
    setCursor(params.length >= 2 ? max(params[1], 1) - 1 : 0, params.count - 1);
    return true;
  }

  bool linePositionAbsolute(Params params) {
    setCursor(buffer.x, params.count - 1);
    return true;
  }

  bool verticalPositionRelative(Params params) {
    moveCursor(0, params.count);
    return true;
  }

  bool setScrollRegion(Params params) {
    final top = params.count;
    var bottom = params.length < 2 ? 0 : params[1];
    if (bottom == 0 || bottom > service.rows) bottom = service.rows;
    if (bottom > top) {
      buffer.scrollTop = top - 1;
      buffer.scrollBottom = bottom - 1;
      setCursor(0, 0);
    }
    return true;
  }

  void saveCursor() => buffer.saved = SavedCursor(
    x: buffer.x,
    y: buffer.row,
    fg: attributes.fg,
    bg: attributes.bg,
    charset: charsetService.charset,
  );

  /// Extended attributes are not saved.
  void restoreCursor() {
    final saved = buffer.saved;
    buffer.x = saved.x;
    buffer.y = max(saved.y - buffer.ybase, 0);
    attributes.fg = saved.fg;
    attributes.bg = saved.bg;
    charsetService.charset = saved.charset;
    restrictCursor();
  }
}
