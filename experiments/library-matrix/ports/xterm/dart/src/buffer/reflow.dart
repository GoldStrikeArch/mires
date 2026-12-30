/// Rewrapping of wrapped lines when the width changes. One group is a line and the wrapped lines
/// below it.
library;

import 'dart:math';

import 'attributes.dart';
import 'buffer_line.dart';
import 'circular_list.dart';

typedef LineRange = ({int start, int count});
typedef Insertion = ({int start, List<BufferLine> lines});

/// The length of a line of a group, without the empty last cell that a wide character leaves when
/// it wraps.
int _wrappedLength(List<BufferLine> group, int index, int cols) {
  if (index == group.length - 1) return group[index].trimmedLength;
  final endsEmpty = !group[index].hasContent(cols - 1) && group[index].width(cols - 1) == 1;
  return endsEmpty && group[index + 1].width(0) == 2 ? cols - 1 : cols;
}

/// Moves cells up within every group and returns the lines that are left empty.
List<LineRange> unwrapLines(
  CircularList<BufferLine> lines, {
  required int oldCols,
  required int newCols,
  required int cursorRow,
  required Cell empty,
  required bool reflowCursorLine,
}) {
  final toRemove = <LineRange>[];
  for (var y = 0; y < lines.length - 1; y++) {
    var end = y + 1;
    var next = lines[end];
    if (next == null || !next.isWrapped) continue;

    final group = [lines[y]!];
    while (end < lines.length && next!.isWrapped) {
      group.add(next);
      next = lines[++end];
    }
    if (!reflowCursorLine && cursorRow >= y && cursorRow < end) {
      y += group.length - 1;
      continue;
    }

    var to = 0;
    var toCol = _wrappedLength(group, to, oldCols);
    var from = 1;
    var fromCol = 0;
    while (from < group.length) {
      final fromLength = _wrappedLength(group, from, oldCols);
      final count = min(fromLength - fromCol, newCols - toCol);
      group[to].copyCellsFrom(group[from], fromCol, toCol, count);
      toCol += count;
      if (toCol == newCols) {
        to++;
        toCol = 0;
      }
      fromCol += count;
      if (fromCol == fromLength) {
        from++;
        fromCol = 0;
      }
      // A wide character must not be cut at the end of the line above.
      if (toCol == 0 && to != 0 && group[to - 1].width(newCols - 1) == 2) {
        group[to].copyCellsFrom(group[to - 1], newCols - 1, toCol++, 1);
        group[to - 1].setCell(newCols - 1, empty);
      }
    }
    group[to].replaceCells(toCol, newCols, empty);

    var removable = 0;
    for (var i = group.length - 1; i > 0; i--) {
      if (i <= to && group[i].trimmedLength != 0) break;
      removable++;
    }
    if (removable > 0) toRemove.add((start: y + group.length - removable, count: removable));
    y += group.length - 1;
  }
  return toRemove;
}

/// Takes the emptied lines out in one pass and returns how many there were.
int removeLines(CircularList<BufferLine> lines, List<LineRange> ranges) {
  final layout = <int>[];
  var next = 0;
  var removed = 0;
  for (var i = 0; i < lines.length; i++) {
    if (next < ranges.length && ranges[next].start == i) {
      final count = ranges[next++].count;
      lines.observer.onDelete(i - removed, count);
      i += count - 1;
      removed += count;
    } else {
      layout.add(i);
    }
  }
  final kept = [for (final index in layout) lines[index]];
  for (var i = 0; i < kept.length; i++) {
    lines[i] = kept[i];
  }
  lines.length = kept.length;
  return removed;
}

/// The line lengths of a group at a smaller width. A line is one cell shorter if a wide character
/// would be cut.
List<int> _narrowerLengths(List<BufferLine> group, int oldCols, int newCols) {
  final lengths = <int>[];
  var needed = 0;
  for (var i = 0; i < group.length; i++) {
    needed += _wrappedLength(group, i, oldCols);
  }
  var col = 0;
  var line = 0;
  var available = 0;
  while (available < needed) {
    if (needed - available < newCols) {
      lengths.add(needed - available);
      break;
    }
    col += newCols;
    final oldLength = _wrappedLength(group, line, oldCols);
    if (col > oldLength) {
      col -= oldLength;
      line++;
    }
    final endsWithWide = group[line].width(col - 1) == 2;
    if (endsWithWide) col--;
    final length = endsWithWide ? newCols - 1 : newCols;
    lengths.add(length);
    available += length;
  }
  return lengths;
}

/// Rewraps a group to a smaller width. Appends the lines it needs in addition to [group] and
/// returns how many there are; -1 if a line of empty cells needs none at all.
int wrapGroup(List<BufferLine> group, {required int oldCols, required int newCols, required Cell empty}) {
  final oldCount = group.length;
  final lastLength = group.last.trimmedLength;
  final lengths = _narrowerLengths(group, oldCols, newCols);
  final linesToAdd = lengths.length - oldCount;
  for (var i = 0; i < linesToAdd; i++) {
    group.add(BufferLine(newCols, empty, isWrapped: true));
  }

  // Backwards, because the cells move down within the same lines.
  var to = lengths.length - 1;
  var toCol = to >= 0 ? lengths[to] : 0;
  var from = oldCount - 1;
  var fromCol = lastLength;
  while (from >= 0 && to >= 0) {
    final count = min(fromCol, toCol);
    group[to].copyCellsFrom(group[from], fromCol - count, toCol - count, count, reverse: true);
    toCol -= count;
    if (toCol == 0) {
      to--;
      if (to >= 0) toCol = lengths[to];
    }
    fromCol -= count;
    if (fromCol == 0) {
      from--;
      fromCol = _wrappedLength(group, max(from, 0), oldCols);
    }
  }

  // A wide character that moved to the next line leaves an empty cell.
  for (var i = 0; i < lengths.length; i++) {
    if (lengths[i] < newCols) group[i].setCell(lengths[i], empty);
  }
  return linesToAdd;
}

/// Puts the added lines into the list in one pass, dropping lines at the start that do not fit.
/// [insertions] start with the last one.
void insertLines(CircularList<BufferLine> lines, List<Insertion> insertions, int inserted) {
  final originals = [for (var i = 0; i < lines.length; i++) lines[i]];
  final events = <({int index, int amount})>[];
  var original = originals.length - 1;
  var next = 0;
  var insertedSoFar = 0;
  lines.length = min(lines.maxLength, originals.length + inserted);
  for (var i = lines.length - 1; i >= 0; i--) {
    if (next < insertions.length && insertions[next].start > original + insertedSoFar) {
      final added = insertions[next++].lines;
      for (final line in added.reversed) {
        lines.setUnchecked(i--, line);
      }
      i++;
      events.add((index: original + 1, amount: added.length));
      insertedSoFar += added.length;
    } else {
      lines[i] = originals[original--];
    }
  }
  var emitted = 0;
  for (final (:index, :amount) in events.reversed) {
    lines.observer.onInsert(index + emitted, amount);
    emitted += amount;
  }
  final overflow = originals.length + inserted - lines.maxLength;
  if (overflow > 0) lines.observer.onTrim(overflow);
}
