// The tokenizer's number, string, template and regular expression literals.

import 'ast.dart';
import 'char_codes.dart';
import 'chars.dart';
import 'host.dart';
import 'parser.dart';
import 'regexp_validator.dart';
import 'tokenizer.dart';
import 'tokens.dart';

/// Thrown for a malformed escape inside a template, which is only an error if the template is untagged.
class _InvalidTemplateEscape implements Exception {
  const _InvalidTemplateEscape();
}

bool _isOctalDigit(int code) => code >= $0 && code <= $7;

extension Literals on Parser {
  // Numbers

  /// Reads digits of the radix: [length] of them if given, otherwise as many as there are, with
  /// separators. Returns null if there are too few. The value is a double for any number of digits.
  double? _readInt(int radix, {int? length, bool maybeLegacyOctal = false}) {
    final allowSeparators = ecmaVersion >= 12 && length == null;
    final isLegacyOctal = maybeLegacyOctal && codeAt(pos) == $0;
    final start = pos;
    var total = 0.0;
    var lastCode = 0;
    while (length == null || pos - start < length) {
      final code = codeAt(pos);
      if (allowSeparators && code == $underscore) {
        if (isLegacyOctal) raise(pos, 'Numeric separator is not allowed in legacy octal numeric literals');
        if (lastCode == $underscore) raise(pos, 'Numeric separator must be exactly one underscore');
        if (pos == start) raise(pos, 'Numeric separator is not allowed at the first of digits');
        lastCode = code;
        pos++;
        continue;
      }
      final digit = switch (code) {
        >= $a => code - $a + 10,
        >= $A => code - $A + 10,
        >= $0 && <= $9 => code - $0,
        _ => radix,
      };
      if (digit >= radix) break;
      lastCode = code;
      total = total * radix + digit;
      pos++;
    }
    if (allowSeparators && lastCode == $underscore) {
      raise(pos - 1, 'Numeric separator is not allowed at the last of digits');
    }
    return pos == start || length != null && pos - start != length ? null : total;
  }

  void readNumericToken() {
    final next = codeAt(pos) == $0 ? codeAt(pos + 1) : endOfInput;
    if (next == $x || next == $X) {
      _readRadixNumber(16);
    } else if (ecmaVersion >= 6 && (next == $o || next == $O)) {
      _readRadixNumber(8);
    } else if (ecmaVersion >= 6 && (next == $b || next == $B)) {
      _readRadixNumber(2);
    } else {
      readNumber(startsWithDot: false);
    }
  }

  void _finishNumber(LiteralValue value) {
    literal = value;
    finishToken(Token.num);
  }

  /// The value of the digits from [start], before the suffix, which it skips.
  BigIntValue _readBigInt(int start, int radix) {
    final digits = input.substring(start, pos).replaceAll('_', '');
    pos++;
    return BigIntValue(BigInt.parse(digits, radix: radix));
  }

  void _checkNumberEnd() {
    if (isIdentifierStart(fullCodeAt(pos))) raise(pos, 'Identifier directly after number');
  }

  void _readRadixNumber(int radix) {
    pos += 2;
    final digits = pos;
    final number = _readInt(radix) ?? raise(start + 2, 'Expected number in radix $radix');
    if (ecmaVersion >= 11 && codeAt(pos) == $n) {
      _finishNumber(_readBigInt(digits, radix));
    } else {
      _checkNumberEnd();
      _finishNumber(NumberValue(number));
    }
  }

  void readNumber({required bool startsWithDot}) {
    final start = pos;
    if (!startsWithDot && _readInt(10, maybeLegacyOctal: true) == null) raise(start, 'Invalid number');
    var octal = pos - start >= 2 && input.codeUnitAt(start) == $0;
    if (octal && strict) raise(start, 'Invalid number');
    var next = codeAt(pos);
    if (!octal && !startsWithDot && ecmaVersion >= 11 && next == $n) {
      final value = _readBigInt(start, 10);
      _checkNumberEnd();
      _finishNumber(value);
      return;
    }
    if (octal && input.substring(start, pos).codeUnits.any((code) => code == $8 || code == $9)) octal = false;
    if (next == $dot && !octal) {
      pos++;
      _readInt(10);
      next = codeAt(pos);
    }
    if ((next == $E || next == $e) && !octal) {
      pos++;
      next = codeAt(pos);
      if (next == $plus || next == $minus) pos++;
      if (_readInt(10) == null) raise(start, 'Invalid number');
    }
    _checkNumberEnd();
    final text = input.substring(start, pos);
    final value = octal ? int.parse(text, radix: 8).toDouble() : double.parse(text.replaceAll('_', ''));
    _finishNumber(NumberValue(value));
  }

  // Strings

  /// Reads the digits of a `\u` escape, with or without braces.
  int readCodePoint() {
    if (codeAt(pos) != $openBrace) return _readHexChar(4).toInt();
    if (ecmaVersion < 6) unexpected();
    final codePos = ++pos;
    final code = _readHexChar(input.indexOf('}', pos) - pos);
    pos++;
    if (code > 0x10ffff) invalidStringToken(codePos, 'Code point out of bounds');
    return code.toInt();
  }

  void readString(int quote) {
    var out = '';
    var chunkStart = ++pos;
    while (true) {
      final code = codeAt(pos);
      if (code == endOfInput) raise(start, 'Unterminated string constant');
      if (code == quote) break;
      if (code == $backslash) {
        out += input.substring(chunkStart, pos);
        out += _readEscapedChar(inTemplate: false);
        chunkStart = pos;
      } else if (code == 0x2028 || code == 0x2029) {
        if (ecmaVersion < 10) raise(start, 'Unterminated string constant');
        pos++;
        startLine();
      } else {
        if (isNewLine(code)) raise(start, 'Unterminated string constant');
        pos++;
      }
    }
    out += input.substring(chunkStart, pos++);
    literal = StringValue(out);
    finishToken(Token.string, out);
  }

  /// Raises a syntax error, or in a template a failure that only untagged templates report.
  Never invalidStringToken(int position, String message) {
    if (inTemplateElement && ecmaVersion >= 9) throw const _InvalidTemplateEscape();
    raise(position, message);
  }

  String _readEscapedChar({required bool inTemplate}) {
    final code = codeAt(++pos);
    pos++;
    switch (code) {
      case endOfInput:
        // The literal is unterminated.
        return '';
      case $n:
        return '\n';
      case $r:
        return '\r';
      case $x:
        return String.fromCharCode(_readHexChar(2).toInt());
      case $u:
        return String.fromCharCode(readCodePoint());
      case $t:
        return '\t';
      case $b:
        return '\b';
      case $v:
        return '\v';
      case $f:
        return '\f';
      case $8 || $9:
        if (strict) invalidStringToken(pos - 1, 'Invalid escape sequence');
        if (inTemplate) invalidStringToken(pos - 1, 'Invalid escape sequence in template string');
      case >= $0 && <= $7:
        return _readOctalEscape(inTemplate: inTemplate);
      case _ when isNewLine(code):
        if (code == $cr && codeAt(pos) == $lf) pos++;
        startLine();
        return '';
    }
    return String.fromCharCode(code);
  }

  /// Reads up to three octal digits, of which the first is already consumed, up to `\377`.
  String _readOctalEscape({required bool inTemplate}) {
    final start = pos - 1;
    var end = pos;
    while (end < start + 3 && _isOctalDigit(codeAt(end))) {
      end++;
    }
    if (int.parse(input.substring(start, end), radix: 8) > 255) end--;
    final digits = input.substring(start, end);
    pos = end;
    final next = codeAt(pos);
    if ((digits != '0' || next == $8 || next == $9) && (strict || inTemplate)) {
      invalidStringToken(start - 1, inTemplate ? 'Octal literal in template string' : 'Octal literal in strict mode');
    }
    return String.fromCharCode(int.parse(digits, radix: 8));
  }

  double _readHexChar(int length) {
    final codePos = pos;
    return _readInt(16, length: length) ?? invalidStringToken(codePos, 'Bad character escape sequence');
  }

  // Templates

  void tryReadTemplateToken() {
    inTemplateElement = true;
    try {
      _readTemplateToken();
    } on _InvalidTemplateEscape {
      _readInvalidTemplateToken();
    }
    inTemplateElement = false;
  }

  void _readTemplateToken() {
    var out = '';
    var chunkStart = pos;
    while (true) {
      final code = codeAt(pos);
      if (code == endOfInput) raise(start, 'Unterminated template');
      final isSubstitution = code == $dollar && codeAt(pos + 1) == $openBrace;
      if (code == $backquote || isSubstitution) {
        if (pos == start && (type == Token.template || type == Token.invalidTemplate)) {
          pos += isSubstitution ? 2 : 1;
          finishToken(isSubstitution ? Token.dollarBraceL : Token.backQuote);
          return;
        }
        finishToken(Token.template, out + input.substring(chunkStart, pos));
        return;
      }
      if (code == $backslash) {
        out += input.substring(chunkStart, pos);
        out += _readEscapedChar(inTemplate: true);
        chunkStart = pos;
      } else if (isNewLine(code)) {
        out += input.substring(chunkStart, pos);
        pos++;
        if (code == $cr && codeAt(pos) == $lf) pos++;
        out += code == $cr ? '\n' : String.fromCharCode(code);
        startLine();
        chunkStart = pos;
      } else {
        pos++;
      }
    }
  }

  /// Skips to the end of a template element with a malformed escape.
  void _readInvalidTemplateToken() {
    for (; pos < input.length; pos++) {
      final code = input.codeUnitAt(pos);
      if (code == $backquote || code == $dollar && codeAt(pos + 1) == $openBrace) {
        finishToken(Token.invalidTemplate, input.substring(start, pos));
        return;
      }
      if (code == $backslash) {
        pos++;
      } else if (isNewLine(code)) {
        if (code == $cr && codeAt(pos + 1) == $lf) pos++;
        curLine++;
        lineStart = pos + 1;
      }
    }
    raise(start, 'Unterminated template');
  }

  // Regular expressions

  /// Reads a regular expression literal after its opening slash.
  void readRegexp() {
    final start = pos;
    var escaped = false;
    var inClass = false;
    while (true) {
      final code = codeAt(pos);
      if (code == endOfInput || isNewLine(code)) raise(start, 'Unterminated regular expression');
      if (escaped) {
        escaped = false;
      } else {
        if (code == $slash && !inClass) break;
        if (code == $openBracket) inClass = true;
        if (code == $closeBracket) inClass = false;
        escaped = code == $backslash;
      }
      pos++;
    }
    final pattern = input.substring(start, pos);
    pos++;
    final flagsStart = pos;
    final flags = readWord1();
    if (containsEsc) unexpected(flagsStart);
    try {
      RegExpValidator(pattern, flags, ecmaVersion).validate();
    } on RegExpSyntaxError catch (error) {
      raise(start, error.message);
    }
    literal = RegExpValue(pattern, flags, isValid: isHostRegExp(pattern, flags));
    finishToken(Token.regexp);
  }
}
