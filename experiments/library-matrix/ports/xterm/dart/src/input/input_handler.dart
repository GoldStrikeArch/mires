import 'dart:math';

import '../buffer/attributes.dart';
import '../buffer/buffer.dart';
import '../buffer/buffer_service.dart';
import '../buffer/links.dart';
import '../parser/escape_sequence_parser.dart';
import 'charsets.dart';
import 'modes.dart';
import 'print.dart';
import 'register_handlers.dart';

/// The rows a write has touched, for a renderer.
class DirtyRows {
  int start = 0;
  int end = 0;

  void clear(int y) {
    start = y;
    end = y;
  }

  void mark(int y) {
    if (y < start) {
      start = y;
    } else if (y > end) {
      end = y;
    }
  }

  void markRange(int first, int last) {
    start = min(start, min(first, last));
    end = max(end, max(first, last));
  }
}

/// The state that sequences act on. The handlers are extensions in the files next to this one,
/// grouped by topic.
class InputHandler {
  InputHandler(BufferOptions options, LinkService links, int cols, int rows, this.onReply)
    : links = links,
      service = BufferService(options, links, cols, rows) {
    parser = EscapeSequenceParser(print: printRun);
    registerHandlers();
  }

  final BufferService service;
  final LinkService links;
  final void Function(String reply) onReply;
  late final EscapeSequenceParser parser;
  final charsetService = CharsetService();
  final dirtyRows = DirtyRows();
  Attributes attributes = Attributes();
  Modes modes = Modes();
  MouseProtocol mouseProtocol = .none;
  MouseEncoding mouseEncoding = .standard;

  // These survive a reset.
  bool cursorHidden = false;
  bool convertEol = false;
  bool cursorBlink = false;
  String windowTitle = '';
  String iconName = '';

  Buffer get buffer => service.buffer;

  /// Erased cells keep the background colour and nothing else.
  Attributes get eraseAttributes => Attributes(bg: attributes.bg & (ColorBits.modeMask | ColorBits.rgbMask));

  Cell get eraseCell => Cell.empty(eraseAttributes);

  /// RIS.
  void fullReset() {
    parser.reset();
    attributes = Attributes();
    service.reset();
    markScrollRegion();
    charsetService.reset();
    modes = Modes();
    mouseProtocol = .none;
    mouseEncoding = .standard;
  }

  void markCursorRow() => dirtyRows.mark(buffer.y);

  void markScrollRegion() => dirtyRows.markRange(buffer.scrollTop, buffer.scrollBottom);

  void scroll({bool isWrapped = false}) {
    service.scroll(eraseAttributes, isWrapped: isWrapped);
    markScrollRegion();
  }

  /// Moves the cursor into the screen, or into the scroll region in origin mode.
  void restrictCursor([int? maxCol]) {
    final buffer = this.buffer;
    buffer.x = min(maxCol ?? service.cols - 1, max(0, buffer.x));
    buffer.y = modes.origin
        ? min(buffer.scrollBottom, max(buffer.scrollTop, buffer.y))
        : min(service.rows - 1, max(0, buffer.y));
    markCursorRow();
  }

  void setCursor(int x, int y) {
    markCursorRow();
    buffer.x = x;
    buffer.y = modes.origin ? buffer.scrollTop + y : y;
    restrictCursor();
    markCursorRow();
  }

  void moveCursor(int x, int y) {
    restrictCursor();
    setCursor(buffer.x + x, buffer.y + y);
  }
}
