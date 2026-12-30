import 'dart:math';
import 'dart:typed_data';

import '../buffer/attributes.dart';
import '../parser/params.dart';
import 'char_widths.dart';
import 'input_handler.dart';

/// Printing characters into the grid.
extension Printing on InputHandler {
  void printRun(Uint32List data, int start, int end) {
    final buffer = this.buffer;
    final attributes = this.attributes;
    final charset = charsetService.charset;
    final cols = service.cols;
    var line = buffer.cursorLine;
    markCursorRow();

    // Printing over the second half of a wide character clears the first.
    if (buffer.x > 0 && end > start && line.width(buffer.x - 1) == 2) {
      line.setCodepoint(buffer.x - 1, 0, 1, attributes);
    }

    var preceding = parser.preceding;
    for (var i = start; i < end; i++) {
      var code = data[i];
      if (code < 127 && charset != null) code = charset[code] ?? code;

      final properties = CharProperties.of(code, preceding);
      final width = properties.width;
      final shouldJoin = properties.shouldJoin;
      final oldWidth = shouldJoin ? preceding.width : 0;
      preceding = properties;

      final linkId = attributes.extended.urlId;
      if (linkId != 0) links.addLine(buffer.markers, linkId, buffer.row);

      if (buffer.x + width - oldWidth > cols) {
        if (modes.wraparound) {
          // The last cells move along when the character that is being extended no longer fits.
          final oldLine = line;
          final oldCol = buffer.x - oldWidth;
          buffer.x = oldWidth;
          buffer.y++;
          if (buffer.y == buffer.scrollBottom + 1) {
            buffer.y--;
            scroll(isWrapped: true);
          } else {
            buffer.y = min(buffer.y, service.rows - 1);
            buffer.cursorLine.isWrapped = true;
          }
          line = buffer.cursorLine;
          if (oldWidth > 0) line.copyCellsFrom(oldLine, oldCol, 0, oldWidth);
          for (var col = oldCol; col < cols; col++) {
            oldLine.setCodepoint(col, 0, 1, attributes);
          }
        } else {
          buffer.x = cols - 1;
          if (width == 2) continue;
        }
      }

      if (shouldJoin && buffer.x > 0) {
        final offset = line.width(buffer.x - 1) > 0 ? 1 : 2;
        line.addCodepoint(buffer.x - offset, code, width);
        for (var added = width - oldWidth; added > 0; added--) {
          line.setCodepoint(buffer.x++, 0, 0, attributes);
        }
        continue;
      }

      if (modes.insert) {
        line.insertCells(buffer.x, width - oldWidth, Cell.empty(attributes));
        if (line.width(cols - 1) == 2) line.setCodepoint(cols - 1, 0, 1, attributes);
      }

      line.setCodepoint(buffer.x++, code, width, attributes);
      for (var rest = width - 1; rest > 0; rest--) {
        line.setCodepoint(buffer.x++, 0, 0, attributes);
      }
    }
    parser.preceding = preceding;

    // What is left of a wide character whose first half was overwritten.
    if (buffer.x < cols && end > start && line.width(buffer.x) == 0 && !line.hasContent(buffer.x)) {
      line.setCodepoint(buffer.x, 0, 1, attributes);
    }
    markCursorRow();
  }

  /// REP.
  bool repeatPrecedingCharacter(Params params) {
    final preceding = parser.preceding;
    if (preceding == CharProperties.none) return true;
    final codepoints = buffer.cursorLine.text(buffer.x - preceding.width).runes.toList();
    final data = Uint32List(codepoints.length * params.count);
    for (var i = 0; i < data.length; i += codepoints.length) {
      data.setAll(i, codepoints);
    }
    printRun(data, 0, data.length);
    return true;
  }
}
