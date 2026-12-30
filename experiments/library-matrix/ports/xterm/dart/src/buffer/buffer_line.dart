import 'dart:math';
import 'dart:typed_data';

import 'attributes.dart';

/// 32-bit words per cell: content, foreground, background.
const _cellSize = 3;
const _fg = 1;
const _bg = 2;

/// One row of cells. Combined text and extended attributes live beside the packed words and are
/// only meaningful where a cell's flags say so.
class BufferLine {
  BufferLine(int cols, Cell fill, {this.isWrapped = false}) : _data = Uint32List(cols * _cellSize), _length = cols {
    for (var i = 0; i < cols; i++) {
      setCell(i, fill);
    }
  }

  BufferLine._copy(BufferLine line)
    : _data = Uint32List.fromList(line._data),
      _length = line._length,
      _combined = {...line._combined},
      _extended = {...line._extended},
      isWrapped = line.isWrapped;

  Uint32List _data;
  int _length;
  Map<int, String> _combined = {};
  Map<int, ExtendedAttrs> _extended = {};
  bool isWrapped;

  int get length => _length;

  BufferLine clone() => BufferLine._copy(this);

  /// Reads outside of the line are 0: a wide character cut off at the end of a line reports a
  /// trimmed length one past the line, and the cursor may stand past the last column.
  int _word(int index, [int member = 0]) {
    final at = index * _cellSize + member;
    return at >= 0 && at < _data.length ? _data[at] : 0;
  }

  /// Writes outside of the line are dropped, for the same reasons.
  void _write(int index, int content, int fg, int bg) {
    final start = index * _cellSize;
    if (start < 0 || start >= _data.length) return;
    _data[start] = content;
    _data[start + _fg] = fg;
    _data[start + _bg] = bg;
  }

  int width(int index) => _word(index) >>> Content.widthShift;
  bool hasWidth(int index) => _word(index) & Content.widthMask != 0;
  bool hasContent(int index) => _word(index) & Content.hasContent != 0;
  int fg(int index) => _word(index, _fg);
  int bg(int index) => _word(index, _bg);
  bool _isProtected(int index) => _word(index, _bg) & BgFlags.protected != 0;

  /// The text of a cell, empty for an empty cell.
  String text(int index) {
    final content = _word(index);
    if (content & Content.isCombined != 0) return _combined[index]!;
    final codepoint = content & Content.codepointMask;
    return codepoint == 0 ? '' : String.fromCharCode(codepoint);
  }

  Cell loadCell(int index, Cell cell) {
    cell.content = _word(index);
    cell.fg = _word(index, _fg);
    cell.bg = _word(index, _bg);
    if (cell.isCombined) cell.combined = _combined[index]!;
    if (cell.hasExtended) cell.extended = _extended[index]!;
    return cell;
  }

  void setCell(int index, Cell cell) {
    if (cell.isCombined) _combined[index] = cell.combined;
    if (cell.hasExtended) _extended[index] = cell.extended;
    _write(index, cell.content, cell.fg, cell.bg);
  }

  void setCodepoint(int index, int codepoint, int width, Attributes attributes) {
    if (attributes.hasExtended) _extended[index] = attributes.extended;
    _write(index, codepoint | (width << Content.widthShift), attributes.fg, attributes.bg);
  }

  /// Stacks a combining character onto a cell. A width of 0 keeps the cell's width.
  void addCodepoint(int index, int codepoint, int width) {
    var content = _word(index);
    if (content & Content.isCombined != 0) {
      _combined[index] = _combined[index]! + String.fromCharCode(codepoint);
    } else if (content & Content.codepointMask != 0) {
      _combined[index] = String.fromCharCodes([content & Content.codepointMask, codepoint]);
      content = (content & ~Content.codepointMask) | Content.isCombined;
    } else {
      content = codepoint | (1 << Content.widthShift);
    }
    if (width != 0) content = (content & ~Content.widthMask) | (width << Content.widthShift);
    _write(index, content, fg(index), bg(index));
  }

  void insertCells(int position, int count, Cell fill) {
    position %= _length;
    if (position > 0 && width(position - 1) == 2) setCodepoint(position - 1, 0, 1, fill);
    if (count < _length - position) {
      final cell = Cell();
      for (var i = _length - position - count - 1; i >= 0; i--) {
        setCell(position + count + i, loadCell(position + i, cell));
      }
      for (var i = 0; i < count; i++) {
        setCell(position + i, fill);
      }
    } else {
      for (var i = position; i < _length; i++) {
        setCell(i, fill);
      }
    }
    if (width(_length - 1) == 2) setCodepoint(_length - 1, 0, 1, fill);
  }

  void deleteCells(int position, int count, Cell fill) {
    position %= _length;
    if (count < _length - position) {
      final cell = Cell();
      for (var i = 0; i < _length - position - count; i++) {
        setCell(position + i, loadCell(position + count + i, cell));
      }
      for (var i = _length - count; i < _length; i++) {
        setCell(i, fill);
      }
    } else {
      for (var i = position; i < _length; i++) {
        setCell(i, fill);
      }
    }
    if (position > 0 && width(position - 1) == 2) setCodepoint(position - 1, 0, 1, fill);
    if (width(position) == 0 && !hasContent(position)) setCodepoint(position, 0, 1, fill);
  }

  void replaceCells(int start, int end, Cell fill, {bool respectProtect = false}) {
    bool isOpen(int index) => !respectProtect || !_isProtected(index);
    if (start > 0 && width(start - 1) == 2 && isOpen(start - 1)) setCodepoint(start - 1, 0, 1, fill);
    if (end < _length && width(end - 1) == 2 && isOpen(end)) setCodepoint(end, 0, 1, fill);
    for (var i = start; i < end && i < _length; i++) {
      if (isOpen(i)) setCell(i, fill);
    }
  }

  /// Shrinking keeps the memory, so growing back is free of copies.
  void resize(int cols, Cell fill) {
    if (cols == _length) return;
    final words = cols * _cellSize;
    if (cols > _length) {
      if (_data.buffer.lengthInBytes >= words * Uint32List.bytesPerElement) {
        _data = _data.buffer.asUint32List(0, words);
      } else {
        _data = Uint32List(words)..setAll(0, _data);
      }
      for (var i = _length; i < cols; i++) {
        setCell(i, fill);
      }
    } else {
      _data = Uint32List.sublistView(_data, 0, words);
      _combined.removeWhere((index, _) => index >= cols);
      _extended.removeWhere((index, _) => index >= cols);
    }
    _length = cols;
  }

  void fill(Cell fill, {bool respectProtect = false}) {
    if (respectProtect) {
      for (var i = 0; i < _length; i++) {
        if (!_isProtected(i)) setCell(i, fill);
      }
      return;
    }
    _combined = {};
    _extended = {};
    for (var i = 0; i < _length; i++) {
      setCell(i, fill);
    }
  }

  void copyFrom(BufferLine line) {
    if (_length == line._length) {
      _data.setAll(0, line._data);
    } else {
      _data = Uint32List.fromList(line._data);
    }
    _length = line._length;
    _combined = {...line._combined};
    _extended = {...line._extended};
    isWrapped = line.isWrapped;
  }

  int get trimmedLength {
    for (var i = _length - 1; i >= 0; i--) {
      if (hasContent(i)) return i + width(i);
    }
    return 0;
  }

  /// Copies cells of a line, which may be this one, and all of its combined text from [sourceCol]
  /// on.
  void copyCellsFrom(BufferLine source, int sourceCol, int col, int count, {bool reverse = false}) {
    if (reverse) {
      for (var i = count - 1; i >= 0; i--) {
        _copyCell(source, sourceCol + i, col + i);
      }
    } else {
      for (var i = 0; i < count; i++) {
        _copyCell(source, sourceCol + i, col + i);
      }
    }
    if (source._combined.isEmpty) return;
    // In ascending order: within one line, text may be overwritten before it is read.
    for (final index in source._combined.keys.toList()..sort()) {
      if (index >= sourceCol) _combined[index - sourceCol + col] = source._combined[index]!;
    }
  }

  void _copyCell(BufferLine source, int from, int to) {
    final bg = source.bg(from);
    _write(to, source._word(from), source.fg(from), bg);
    if (bg & BgFlags.hasExtended != 0) _extended[to] = source._extended[from]!;
  }

  /// The text of the line up to its last cell with content.
  String trimmedText() {
    final end = min(_length, trimmedLength);
    final result = StringBuffer();
    for (var col = 0; col < end; col += max(width(col), 1)) {
      final chars = text(col);
      result.write(chars.isEmpty ? ' ' : chars);
    }
    return result.toString();
  }
}
