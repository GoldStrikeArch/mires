import 'attributes.dart';
import 'buffer.dart';
import 'buffer_line.dart';
import 'links.dart';

/// The size of the terminal, its screens, and scrolling.
class BufferService {
  BufferService(this._options, this._links, this.cols, this.rows) : buffers = BufferSet(_options, _links, cols, rows);

  final BufferOptions _options;
  final LinkService _links;
  int cols;
  int rows;
  BufferSet buffers;

  /// Copied for every scrolled line while the erase colour stays the same.
  BufferLine? _cachedBlankLine;

  Buffer get buffer => buffers.active;

  void resize(int newCols, int newRows) {
    cols = newCols;
    rows = newRows;
    buffers.resize(newCols, newRows);
  }

  void reset() => buffers = BufferSet(_options, _links, cols, rows);

  /// Scrolls the scroll region up by one line. The top line goes to the scrollback if the region
  /// starts at the top of the screen.
  void scroll(Attributes erase, {bool isWrapped = false}) {
    final buffer = this.buffer;
    final lines = buffer.lines;
    var blank = _cachedBlankLine;
    if (blank == null || blank.length != cols || blank.fg(0) != erase.fg || blank.bg(0) != erase.bg) {
      blank = _cachedBlankLine = buffer.blankLine(erase, isWrapped: isWrapped);
    }
    blank.isWrapped = isWrapped;

    final top = buffer.ybase + buffer.scrollTop;
    final bottom = buffer.ybase + buffer.scrollBottom;
    if (buffer.scrollTop == 0) {
      final willTrim = lines.isFull;
      if (bottom != lines.length - 1) {
        lines.insert(bottom + 1, blank.clone());
      } else if (willTrim) {
        lines.recycle().copyFrom(blank);
      } else {
        lines.push(blank.clone());
      }
      if (!willTrim) buffer.ybase++;
    } else {
      lines.shiftDown(top + 1, bottom - top);
      lines[bottom] = blank.clone();
    }
    buffer.ydisp = buffer.ybase;
  }
}
