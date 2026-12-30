import 'dart:math';

import '../input/charsets.dart';
import 'attributes.dart';
import 'buffer_line.dart';
import 'circular_list.dart';
import 'links.dart';
import 'reflow.dart';

const _tabStopWidth = 8;

class BufferOptions {
  const BufferOptions({required this.scrollback, required this.reflowCursorLine});

  final int scrollback;
  final bool reflowCursorLine;
}

/// What DECSC saves.
class SavedCursor {
  const SavedCursor({this.x = 0, this.y = 0, this.fg = 0, this.bg = 0, this.charset});

  final int x;
  final int y;
  final int fg;
  final int bg;
  final Charset? charset;

  SavedCursor at(int x, int y) => SavedCursor(x: x, y: y, fg: fg, bg: bg, charset: charset);
}

/// One screen with its scrollback.
class Buffer {
  Buffer(this._options, this._links, this._cols, this._rows, {required this.hasScrollback}) {
    clear();
  }

  final bool hasScrollback;
  final BufferOptions _options;
  final LinkService _links;
  int _cols;
  int _rows;

  late Markers markers;
  late CircularList<BufferLine> lines;

  /// First row of the viewport and first row of the screen, as indexes into [lines].
  int ydisp = 0;
  int ybase = 0;

  /// Cursor, relative to the screen. [x] is one past the last column before a wrap.
  int x = 0;
  int y = 0;
  int scrollTop = 0;
  int scrollBottom = 0;
  Set<int> tabs = {};
  SavedCursor saved = const SavedCursor();

  /// Index in [lines] of the cursor's row.
  int get row => ybase + y;

  BufferLine get cursorLine => lines[row]!;

  BufferLine blankLine(Attributes attributes, {bool isWrapped = false}) =>
      BufferLine(_cols, Cell.empty(attributes), isWrapped: isWrapped);

  int _maxLines(int rows) => hasScrollback ? rows + _options.scrollback : rows;

  void fillViewportRows([Attributes? attributes]) {
    if (lines.length > 0) return;
    for (var i = 0; i < _rows; i++) {
      lines.push(blankLine(attributes ?? Attributes()));
    }
  }

  void clear() {
    ydisp = 0;
    ybase = 0;
    x = 0;
    y = 0;
    markers = Markers(_links);
    lines = CircularList(_maxLines(_rows), markers);
    scrollTop = 0;
    scrollBottom = _rows - 1;
    resetTabStops();
  }

  void resize(int newCols, int newRows) {
    final empty = Cell.empty(Attributes());
    final newMaxLength = _maxLines(newRows);
    if (newMaxLength > lines.maxLength) lines.maxLength = newMaxLength;

    if (lines.length > 0) {
      if (_cols < newCols) _resizeLines(newCols, empty);

      var addToY = 0;
      for (var rows = _rows; rows < newRows; rows++) {
        if (lines.length >= newRows + ybase) continue;
        if (ybase > 0 && lines.length <= ybase + y + addToY + 1) {
          // There is scrollback and nothing below the cursor: scroll up.
          ybase--;
          addToY++;
          if (ydisp > 0) ydisp--;
        } else {
          lines.push(BufferLine(newCols, empty));
        }
      }
      for (var rows = _rows; rows > newRows; rows--) {
        if (lines.length <= newRows + ybase) continue;
        if (lines.length > ybase + y + 1) {
          // A line below the cursor.
          lines.pop();
        } else {
          ybase++;
          ydisp++;
        }
      }

      var savedY = saved.y;
      if (newMaxLength < lines.maxLength) {
        final excess = lines.length - newMaxLength;
        if (excess > 0) {
          lines.trimStart(excess);
          ybase = max(ybase - excess, 0);
          ydisp = max(ydisp - excess, 0);
          savedY = max(savedY - excess, 0);
        }
        lines.maxLength = newMaxLength;
      }

      x = min(x, newCols - 1);
      y = min(y, newRows - 1) + addToY;
      saved = saved.at(min(saved.x, newCols - 1), savedY);
      scrollTop = 0;
    }
    scrollBottom = newRows - 1;

    if (hasScrollback) {
      if (newCols > _cols) {
        _reflowLarger(newCols, newRows, empty);
      } else if (newCols < _cols) {
        _reflowSmaller(newCols, newRows, empty);
        _resizeLines(newCols, empty);
      }
    }
    _cols = newCols;
    _rows = newRows;
  }

  void _resizeLines(int cols, Cell empty) {
    for (var i = 0; i < lines.length; i++) {
      lines[i]!.resize(cols, empty);
    }
  }

  void _reflowLarger(int newCols, int newRows, Cell empty) {
    final toRemove = unwrapLines(
      lines,
      oldCols: _cols,
      newCols: newCols,
      cursorRow: row,
      empty: empty,
      reflowCursorLine: _options.reflowCursorLine,
    );
    if (toRemove.isEmpty) return;
    final removed = removeLines(lines, toRemove);
    for (var i = 0; i < removed; i++) {
      if (ybase == 0) {
        if (y > 0) y--;
        if (lines.length < newRows) lines.push(BufferLine(newCols, empty));
      } else {
        if (ydisp == ybase) ydisp--;
        ybase--;
      }
    }
    saved = saved.at(saved.x, max(saved.y - removed, 0));
  }

  void _reflowSmaller(int newCols, int newRows, Cell empty) {
    final insertions = <Insertion>[];
    var inserted = 0;
    // Backwards, because lines at the start may be trimmed.
    for (var start = lines.length - 1; start >= 0; start--) {
      var line = lines[start];
      if (line == null || !line.isWrapped && line.trimmedLength <= newCols) continue;

      final group = [line];
      while (line!.isWrapped && start > 0) {
        line = lines[--start];
        group.insert(0, line!);
      }
      if (!_options.reflowCursorLine && row >= start && row < start + group.length) continue;

      final end = start + group.length;
      final linesToAdd = wrapGroup(group, oldCols: _cols, newCols: newCols, empty: empty);
      final filled = ybase == 0 && y != lines.length - 1 ? y : lines.length;
      final trimmed = max(0, filled - lines.maxLength + linesToAdd);
      if (linesToAdd > 0) {
        insertions.add((start: end + inserted, lines: group.sublist(end - start)));
        inserted += linesToAdd;
      }

      for (var i = linesToAdd - trimmed; i > 0; i--) {
        if (ybase == 0) {
          if (y < newRows - 1) {
            y++;
            lines.pop();
          } else {
            ybase++;
            ydisp++;
          }
        } else if (ybase < min(lines.maxLength, lines.length + inserted) - newRows) {
          if (ybase == ydisp) ydisp++;
          ybase++;
        }
      }
      saved = saved.at(saved.x, min(saved.y + linesToAdd, ybase + newRows - 1));
    }
    if (insertions.isNotEmpty) insertLines(lines, insertions, inserted);
  }

  void resetTabStops() {
    tabs = {};
    _addTabStops(0);
  }

  void _addTabStops(int from) {
    for (var stop = from; stop < _cols; stop += _tabStopWidth) {
      tabs.add(stop);
    }
  }

  /// Continues the tab stops after a resize from the last one before [col].
  void extendTabStops(int col) => _addTabStops(tabs.contains(col) ? col : previousStop(col));

  int previousStop(int col) {
    do {
      col--;
    } while (!tabs.contains(col) && col > 0);
    return _clampCol(col);
  }

  int nextStop(int col) {
    do {
      col++;
    } while (!tabs.contains(col) && col < _cols);
    return _clampCol(col);
  }

  int _clampCol(int col) => col >= _cols ? _cols - 1 : max(col, 0);
}

/// The normal screen with scrollback and the alternate screen without.
class BufferSet {
  BufferSet(BufferOptions options, LinkService links, int cols, int rows)
    : normal = Buffer(options, links, cols, rows, hasScrollback: true)..fillViewportRows(),
      alternate = Buffer(options, links, cols, rows, hasScrollback: false) {
    active = normal;
  }

  final Buffer normal;
  final Buffer alternate;
  late Buffer active;

  bool get isAlternate => identical(active, alternate);

  /// Returns whether the screen changed.
  bool activateNormal() {
    if (!isAlternate) return false;
    normal.x = alternate.x;
    normal.y = alternate.y;
    alternate.markers.clear();
    alternate.clear();
    active = normal;
    return true;
  }

  bool activateAlternate(Attributes fill) {
    if (isAlternate) return false;
    alternate.fillViewportRows(fill);
    alternate.x = normal.x;
    alternate.y = normal.y;
    active = alternate;
    return true;
  }

  void resize(int cols, int rows) {
    normal.resize(cols, rows);
    alternate.resize(cols, rows);
    normal.extendTabStops(cols);
    alternate.extendTabStops(cols);
  }
}
