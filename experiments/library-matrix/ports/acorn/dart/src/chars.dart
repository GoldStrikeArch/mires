// Character classes. A code is a UTF-16 unit or a code point; [endOfInput] stands for the end of the
// text.

import 'ast.dart';
import 'unicode_tables.dart';

const endOfInput = -1;

final _nonAsciiIdentifierStart = RegExp('[$nonAsciiIdentifierStartChars]');
final _nonAsciiIdentifier = RegExp('[$nonAsciiIdentifierStartChars$nonAsciiIdentifierChars]');
final _nonAsciiWhitespace = RegExp(r'[\u1680\u2000-\u200a\u202f\u205f\u3000\ufeff]');

final lineBreak = RegExp(r'\r\n?|\n|\u2028|\u2029');

bool isNewLine(int code) => code == 10 || code == 13 || code == 0x2028 || code == 0x2029;

bool isNonAsciiWhitespace(int code) => code >= 5760 && _nonAsciiWhitespace.hasMatch(String.fromCharCode(code));

/// How many UTF-16 units a code point takes.
int unitsOf(int code) => code <= 0xffff ? 1 : 2;

/// Linear in [code], like acorn's: astral identifiers are assumed to be rare.
bool _isInAstralSet(int code, List<int> set) {
  var pos = 0x10000;
  for (var i = 0; i < set.length; i += 2) {
    pos += set[i];
    if (pos > code) return false;
    pos += set[i + 1];
    if (pos >= code) return true;
  }
  return false;
}

bool isIdentifierStart(int code, {bool astral = true}) => switch (code) {
  < 65 => code == 36,
  < 91 => true,
  < 97 => code == 95,
  < 123 => true,
  <= 0xffff => code >= 0xaa && _nonAsciiIdentifierStart.hasMatch(String.fromCharCode(code)),
  _ => astral && _isInAstralSet(code, astralIdentifierStartCodes),
};

bool isIdentifierChar(int code, {bool astral = true}) => switch (code) {
  < 48 => code == 36,
  < 58 => true,
  < 65 => false,
  < 91 => true,
  < 97 => code == 95,
  < 123 => true,
  <= 0xffff => code >= 0xaa && _nonAsciiIdentifier.hasMatch(String.fromCharCode(code)),
  _ => astral && (_isInAstralSet(code, astralIdentifierStartCodes) || _isInAstralSet(code, astralIdentifierCodes)),
};

/// The offset after the first line break in [from]..<[end], or -1. CRLF is one break.
int nextLineBreak(String text, int from, int end) {
  for (var i = from; i < end; i++) {
    final code = text.codeUnitAt(i);
    if (isNewLine(code)) return i < end - 1 && code == 13 && text.codeUnitAt(i + 1) == 10 ? i + 2 : i + 1;
  }
  return -1;
}

Position lineInfo(String text, int offset) {
  var line = 1;
  var lineStart = 0;
  while (true) {
    final next = nextLineBreak(text, lineStart, offset);
    if (next < 0) return Position(line, offset - lineStart);
    line++;
    lineStart = next;
  }
}
