// The regular expression validator: character classes, their set notation and class escapes.

import 'char_codes.dart';
import 'chars.dart';
import 'regexp_validator.dart';
import 'unicode_properties.dart';

/// What a class construct can match: nothing was eaten, single characters, or other strings too.
enum CharSet { none, ok, strings }

/// The value of an atom that stands for more than one character.
const _classValue = -1;

extension RegExpClasses on RegExpValidator {
  // Class escapes

  /// Eats `d`, `p{..}` and the like after a backslash.
  CharSet eatCharacterClassEscape() {
    final code = current;
    if (isOneOf(code, 'dDsSwW')) {
      eatValue(_classValue);
      return CharSet.ok;
    }
    if (!switchU || ecmaVersion < 9 || !isOneOf(code, 'pP')) return CharSet.none;
    eatValue(_classValue);
    final result = eat($openBrace) ? _eatUnicodePropertyValueExpression() : CharSet.none;
    if (result == CharSet.none || !eat($closeBrace) || code == $P && result == CharSet.strings) {
      raise('Invalid property name');
    }
    return result;
  }

  /// Eats `name=value`, or a lone name or general category.
  CharSet _eatUnicodePropertyValueExpression() {
    final start = pos;
    final name = _eatPropertyName((code) => isControlLetter(code) || code == $underscore);
    if (name.isNotEmpty && eat($equal)) {
      final value = _eatPropertyValue();
      if (value.isNotEmpty) {
        return switch (isPropertyValue(name, value, ecmaVersion)) {
          true => CharSet.ok,
          false => raise('Invalid property value'),
          null => raise('Invalid property name'),
        };
      }
    }
    pos = start;
    final nameOrValue = _eatPropertyValue();
    if (nameOrValue.isEmpty) return CharSet.none;
    if (isBinaryProperty(nameOrValue, ecmaVersion)) return CharSet.ok;
    if (switchV && isPropertyOfStrings(nameOrValue, ecmaVersion)) return CharSet.strings;
    raise('Invalid property name');
  }

  String _eatPropertyValue() =>
      _eatPropertyName((code) => isControlLetter(code) || isDecimalDigit(code) || code == $underscore);

  String _eatPropertyName(bool Function(int code) isAllowed) {
    var name = '';
    while (isAllowed(current)) {
      name += String.fromCharCode(current);
      advance();
    }
    return name;
  }

  // Classes

  bool eatCharacterClass() {
    if (!eat($openBracket)) return false;
    final negate = eat($caret);
    final result = _classContents();
    if (!eat($closeBracket)) raise('Unterminated character class');
    _checkNegation(result, negate: negate);
    return true;
  }

  void _checkNegation(CharSet result, {required bool negate}) {
    if (negate && result == CharSet.strings) raise('Negated character class may contain strings');
  }

  CharSet _classContents() {
    if (current == $closeBracket) return CharSet.ok;
    if (switchV) return _classSetExpression();
    _nonEmptyClassRanges();
    return CharSet.ok;
  }

  void _nonEmptyClassRanges() {
    while (_eatClassAtom()) {
      final left = lastIntValue;
      if (eat($minus) && _eatClassAtom()) {
        final right = lastIntValue;
        final hasClass = left == _classValue || right == _classValue;
        if (switchU && hasClass) raise('Invalid character class');
        if (!hasClass && left > right) raise('Range out of order in character class');
      }
    }
  }

  bool _eatClassAtom() {
    final start = pos;
    if (eat($backslash)) {
      if (_eatClassEscape()) return true;
      // Make the same message as V8.
      if (switchU) raise(isOneOf(current, 'c01234567') ? 'Invalid class escape' : 'Invalid escape');
      pos = start;
    }
    final code = current;
    return code != endOfInput && code != $closeBracket && eatValue(code);
  }

  bool _eatClassEscape() {
    final start = pos;
    if (current == $b) return eatValue($backspace);
    if (switchU && current == $minus) return eatValue($minus);
    if (!switchU && eat($c)) {
      // `\c` takes digits and the underscore only in a class.
      if (isDecimalDigit(current) || current == $underscore) return eatValue(current % 0x20);
      pos = start;
    }
    return eatCharacterClassEscape() != CharSet.none || eatCharacterEscape();
  }

  // Set notation, with the `v` flag

  Never _raiseInvalidCharacter() => raise('Invalid character in character class');

  CharSet _classSetExpression() {
    var result = CharSet.ok;
    if (!_eatClassSetRange()) {
      result = _eatClassSetOperand();
      if (result == CharSet.none) _raiseInvalidCharacter();
      final start = pos;
      while (eatChars($ampersand, $ampersand)) {
        final operand = current == $ampersand ? CharSet.none : _eatClassSetOperand();
        if (operand == CharSet.none) _raiseInvalidCharacter();
        if (operand != CharSet.strings) result = CharSet.ok;
      }
      if (start != pos) return result;
      while (eatChars($minus, $minus)) {
        if (_eatClassSetOperand() == CharSet.none) _raiseInvalidCharacter();
      }
      if (start != pos) return result;
    }
    while (true) {
      if (_eatClassSetRange()) continue;
      final operand = _eatClassSetOperand();
      if (operand == CharSet.none) return result;
      if (operand == CharSet.strings) result = CharSet.strings;
    }
  }

  bool _eatClassSetRange() {
    final start = pos;
    if (_eatClassSetCharacter()) {
      final left = lastIntValue;
      if (eat($minus) && _eatClassSetCharacter()) {
        if (left > lastIntValue) raise('Range out of order in character class');
        return true;
      }
      pos = start;
    }
    return false;
  }

  CharSet _eatClassSetOperand() {
    if (_eatClassSetCharacter()) return CharSet.ok;
    final result = _eatClassStringDisjunction();
    return result != CharSet.none ? result : _eatNestedClass();
  }

  CharSet _eatNestedClass() {
    final start = pos;
    if (eat($openBracket)) {
      final negate = eat($caret);
      final result = _classContents();
      if (eat($closeBracket)) {
        _checkNegation(result, negate: negate);
        return result;
      }
      pos = start;
    }
    if (eat($backslash)) {
      final result = eatCharacterClassEscape();
      if (result != CharSet.none) return result;
      pos = start;
    }
    return CharSet.none;
  }

  /// Eats `\q{abc|d}`.
  CharSet _eatClassStringDisjunction() {
    final start = pos;
    if (eatChars($backslash, $q)) {
      if (!eat($openBrace)) raise('Invalid escape');
      var result = _classString();
      while (eat($pipe)) {
        if (_classString() == CharSet.strings) result = CharSet.strings;
      }
      if (eat($closeBrace)) return result;
      pos = start;
    }
    return CharSet.none;
  }

  CharSet _classString() {
    var count = 0;
    while (_eatClassSetCharacter()) {
      count++;
    }
    return count == 1 ? CharSet.ok : CharSet.strings;
  }

  bool _eatClassSetCharacter() {
    final start = pos;
    if (eat($backslash)) {
      if (eatCharacterEscape()) return true;
      if (isOneOf(current, '!#%&,-:;<=>@`~')) return eatValue(current);
      if (current == $b) return eatValue($backspace);
      pos = start;
      return false;
    }
    final code = current;
    if (code == endOfInput || code == lookahead && isOneOf(code, r'!#$%&*+,.:;<=>?@^`~')) return false;
    return !isOneOf(code, r'()-/[\]{|}') && eatValue(code);
  }
}
