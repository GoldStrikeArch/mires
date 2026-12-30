// The regular expression validator: disjunctions, terms, groups and escapes. Character classes are
// in regexp_classes.dart.

import 'char_codes.dart';
import 'chars.dart';
import 'regexp_classes.dart';

class RegExpSyntaxError implements Exception {
  const RegExpSyntaxError(this.message);

  final String message;
}

/// An alternative of a disjunction. Groups of the same name must be in alternatives that exclude each
/// other.
class _BranchId {
  _BranchId(this.parent);

  final _BranchId? parent;

  /// The last branch that [isSeparatedFrom] was asked about below this one.
  _BranchId? _mark;

  /// Whether the branches are different alternatives of one disjunction, or inside such.
  bool isSeparatedFrom(_BranchId other) {
    for (_BranchId? branch = this; branch != null; branch = branch.parent) {
      branch._mark = this;
    }
    for (_BranchId? branch = other; branch != null; branch = branch.parent) {
      if (branch._mark == this) return branch != other && branch != this;
    }
    return other != this;
  }
}

class RegExpValidator {
  RegExpValidator(this._source, this._flags, this.ecmaVersion)
    : switchV = _flags.contains('v') && ecmaVersion >= 15,
      _hasU = _flags.contains('u');

  final String _source;
  final String _flags;
  final int ecmaVersion;
  final bool _hasU;

  /// The `v` flag.
  final bool switchV;

  /// Whether the pattern is a sequence of code points, not of UTF-16 units.
  late final bool switchU = switchV || _hasU && ecmaVersion >= 6;

  /// Whether `\k` is always a reference to a named group.
  late bool _switchN = switchV || _hasU && ecmaVersion >= 9;

  int pos = 0;

  /// A double, because any number of digits may follow.
  double lastIntValue = 0;
  String lastStringValue = '';
  bool _lastAssertionIsQuantifiable = false;
  int _numCapturingParens = 0;
  double _maxBackReference = 0;
  final _groupNames = <String, List<_BranchId?>>{};
  final _backReferenceNames = <String>[];
  _BranchId? _branchId;

  void validate() {
    _validateFlags();
    _pattern();
    // A named group turns `\k` into a reference everywhere in the pattern.
    if (!_switchN && ecmaVersion >= 9 && _groupNames.isNotEmpty) {
      _switchN = true;
      _pattern();
    }
  }

  void _validateFlags() {
    final validFlags =
        'gim${ecmaVersion >= 6 ? 'uy' : ''}${ecmaVersion >= 9 ? 's' : ''}'
        '${ecmaVersion >= 13 ? 'd' : ''}${ecmaVersion >= 15 ? 'v' : ''}';
    for (var i = 0; i < _flags.length; i++) {
      final flag = _flags[i];
      if (!validFlags.contains(flag)) throw const RegExpSyntaxError('Invalid regular expression flag');
      if (_flags.contains(flag, i + 1)) throw const RegExpSyntaxError('Duplicate regular expression flag');
    }
    if (ecmaVersion >= 15 && _hasU && _flags.contains('v')) {
      throw const RegExpSyntaxError('Invalid regular expression flag');
    }
  }

  Never raise(String message) => throw RegExpSyntaxError('Invalid regular expression: /$_source/: $message');

  // Characters. `forceU` reads code points even without the `u` flag.

  int _at(int i, {bool forceU = false}) {
    if (i >= _source.length) return endOfInput;
    final code = _source.codeUnitAt(i);
    if (!(forceU || switchU) || code <= 0xd7ff || code >= 0xe000 || i + 1 >= _source.length) return code;
    final next = _source.codeUnitAt(i + 1);
    return next >= 0xdc00 && next <= 0xdfff ? (code << 10) + next - 0x35fdc00 : code;
  }

  int _nextIndex(int i, {bool forceU = false}) =>
      i >= _source.length ? _source.length : i + unitsOf(_at(i, forceU: forceU));

  int get current => _at(pos);

  int get lookahead => _at(_nextIndex(pos));

  void advance({bool forceU = false}) => pos = _nextIndex(pos, forceU: forceU);

  bool eat(int code) {
    if (current != code) return false;
    advance();
    return true;
  }

  bool eatChars(int first, int second) {
    if (_at(pos) != first) return false;
    final next = _nextIndex(pos);
    if (_at(next) != second) return false;
    pos = _nextIndex(next);
    return true;
  }

  // Pattern

  void _pattern() {
    pos = 0;
    lastIntValue = 0;
    lastStringValue = '';
    _lastAssertionIsQuantifiable = false;
    _numCapturingParens = 0;
    _maxBackReference = 0;
    _groupNames.clear();
    _backReferenceNames.clear();
    _branchId = null;

    _disjunction();

    if (pos != _source.length) {
      if (eat($closeParen)) raise("Unmatched ')'");
      if (eat($closeBracket) || eat($closeBrace)) raise('Lone quantifier brackets');
    }
    if (_maxBackReference > _numCapturingParens) raise('Invalid escape');
    if (!_backReferenceNames.every(_groupNames.containsKey)) raise('Invalid named capture referenced');
  }

  void _disjunction() {
    final parent = _branchId;
    do {
      if (ecmaVersion >= 16) _branchId = _BranchId(parent);
      _alternative();
    } while (eat($pipe));
    _branchId = parent;
    if (_eatQuantifier(noError: true)) raise('Nothing to repeat');
    if (eat($openBrace)) raise('Lone quantifier brackets');
  }

  void _alternative() {
    while (pos < _source.length && _eatTerm()) {
      // Each term moves the position.
    }
  }

  bool _eatTerm() {
    if (_eatAssertion()) {
      if (_lastAssertionIsQuantifiable && _eatQuantifier() && switchU) raise('Invalid quantifier');
      return true;
    }
    if (switchU ? _eatAtom() : _eatExtendedAtom()) {
      _eatQuantifier();
      return true;
    }
    return false;
  }

  bool _eatAssertion() {
    final start = pos;
    _lastAssertionIsQuantifiable = false;
    if (eat($caret) || eat($dollar)) return true;
    if (eat($backslash)) {
      if (eat($B) || eat($b)) return true;
      pos = start;
    }
    if (eat($openParen) && eat($question)) {
      final lookbehind = ecmaVersion >= 9 && eat($lessThan);
      if (eat($equal) || eat($exclamation)) {
        _disjunction();
        if (!eat($closeParen)) raise('Unterminated group');
        _lastAssertionIsQuantifiable = !lookbehind;
        return true;
      }
    }
    pos = start;
    return false;
  }

  // Quantifiers

  bool _eatQuantifier({bool noError = false}) {
    if (!eat($asterisk) && !eat($plus) && !eat($question) && !_eatBracedQuantifier(noError: noError)) return false;
    eat($question);
    return true;
  }

  bool _eatBracedQuantifier({required bool noError}) {
    final start = pos;
    if (!eat($openBrace)) return false;
    if (_eatDecimalDigits()) {
      final min = lastIntValue;
      final max = eat($comma) && _eatDecimalDigits() ? lastIntValue : null;
      if (eat($closeBrace)) {
        if (max != null && max < min && !noError) raise('numbers out of order in {} quantifier');
        return true;
      }
    }
    if (switchU && !noError) raise('Incomplete quantifier');
    pos = start;
    return false;
  }

  // Atoms

  bool _eatAtom() =>
      _eatPatternCharacters() ||
      eat($dot) ||
      _eatReverseSolidusAtomEscape() ||
      eatCharacterClass() ||
      _eatUncapturingGroup() ||
      _eatCapturingGroup();

  bool _eatExtendedAtom() =>
      eat($dot) ||
      _eatReverseSolidusAtomEscape() ||
      eatCharacterClass() ||
      _eatUncapturingGroup() ||
      _eatCapturingGroup() ||
      _eatInvalidBracedQuantifier() ||
      _eatExtendedPatternCharacter();

  bool _eatInvalidBracedQuantifier() {
    if (_eatBracedQuantifier(noError: true)) raise('Nothing to repeat');
    return false;
  }

  bool _eatPatternCharacters() {
    final start = pos;
    while (current != endOfInput && !_isSyntaxCharacter(current)) {
      advance();
    }
    return pos != start;
  }

  bool _eatExtendedPatternCharacter() {
    final code = current;
    if (code == endOfInput || isOneOf(code, r'$()*+.?[^|')) return false;
    advance();
    return true;
  }

  // Groups

  bool _eatUncapturingGroup() {
    final start = pos;
    if (eat($openParen)) {
      if (eat($question)) {
        if (ecmaVersion >= 16) _modifiers();
        if (eat($colon)) {
          _disjunction();
          if (eat($closeParen)) return true;
          raise('Unterminated group');
        }
      }
      pos = start;
    }
    return false;
  }

  void _modifiers() {
    final added = _eatModifiers();
    final hasHyphen = eat($minus);
    if (_hasDuplicate(added)) raise('Duplicate regular expression modifiers');
    if (hasHyphen) {
      final removed = _eatModifiers();
      if (added.isEmpty && removed.isEmpty && current == $colon) raise('Invalid regular expression modifiers');
      if (_hasDuplicate(removed) || removed.any(added.contains)) raise('Duplicate regular expression modifiers');
    }
  }

  bool _hasDuplicate(List<int> modifiers) => modifiers.toSet().length != modifiers.length;

  List<int> _eatModifiers() {
    final modifiers = <int>[];
    while (isOneOf(current, 'ims')) {
      modifiers.add(current);
      advance();
    }
    return modifiers;
  }

  bool _eatCapturingGroup() {
    if (!eat($openParen)) return false;
    if (ecmaVersion >= 9) {
      _groupSpecifier();
    } else if (current == $question) {
      raise('Invalid group');
    }
    _disjunction();
    if (!eat($closeParen)) raise('Unterminated group');
    _numCapturingParens++;
    return true;
  }

  void _groupSpecifier() {
    if (!eat($question)) return;
    if (!_eatGroupName()) raise('Invalid group');
    final branch = _branchId;
    final known = _groupNames[lastStringValue];
    if (known == null) {
      _groupNames[lastStringValue] = [branch];
      return;
    }
    // Before ES2025 there are no branches, and a name may not be used twice.
    if (branch == null || known.any((other) => other == null || !other.isSeparatedFrom(branch))) {
      raise('Duplicate capture group name');
    }
    known.add(branch);
  }

  /// Eats `<name>` into [lastStringValue].
  bool _eatGroupName() {
    lastStringValue = '';
    if (!eat($lessThan)) return false;
    if (_eatIdentifierName() && eat($greaterThan)) return true;
    raise('Invalid capture group name');
  }

  bool _eatIdentifierName() {
    lastStringValue = '';
    if (!_eatIdentifierCharacter(isIdentifierStart)) return false;
    while (_eatIdentifierCharacter((code) => isIdentifierChar(code) || code == 0x200c || code == 0x200d)) {}
    return true;
  }

  /// Eats a character of a name into [lastStringValue]. Names take whole characters even without the
  /// `u` flag, since ES2020.
  bool _eatIdentifierCharacter(bool Function(int code) isAllowed) {
    final start = pos;
    final forceU = ecmaVersion >= 11;
    var code = _at(pos, forceU: forceU);
    advance(forceU: forceU);
    if (code == $backslash && _eatUnicodeEscape(forceU: forceU)) code = lastIntValue.toInt();
    if (!isAllowed(code)) {
      pos = start;
      return false;
    }
    lastStringValue += String.fromCharCode(code);
    return true;
  }

  // Escapes

  bool _eatReverseSolidusAtomEscape() {
    final start = pos;
    if (eat($backslash)) {
      if (_eatAtomEscape()) return true;
      pos = start;
    }
    return false;
  }

  bool _eatAtomEscape() {
    if (_eatBackReference() ||
        eatCharacterClassEscape() != CharSet.none ||
        eatCharacterEscape() ||
        _switchN && _eatNamedBackReference()) {
      return true;
    }
    // Make the same message as V8.
    if (switchU) raise(current == $c ? 'Invalid unicode escape' : 'Invalid escape');
    return false;
  }

  bool _eatBackReference() {
    final start = pos;
    if (current < $1 || current > $9 || !_eatDecimalDigits()) return false;
    if (switchU) {
      // The groups are counted at the end of the pattern.
      if (lastIntValue > _maxBackReference) _maxBackReference = lastIntValue;
      return true;
    }
    if (lastIntValue <= _numCapturingParens) return true;
    pos = start;
    return false;
  }

  bool _eatNamedBackReference() {
    if (!eat($k)) return false;
    if (!_eatGroupName()) raise('Invalid named reference');
    _backReferenceNames.add(lastStringValue);
    return true;
  }

  /// Eats an escape for one character into [lastIntValue].
  bool eatCharacterEscape() =>
      _eatControlEscape() ||
      _eatControlLetterEscape() ||
      _eatZero() ||
      _eatHexEscapeSequence() ||
      _eatUnicodeEscape(forceU: false) ||
      !switchU && _eatLegacyOctalEscape() ||
      _eatIdentityEscape();

  /// Eats the current character and notes the value it stands for.
  bool eatValue(int value) {
    lastIntValue = value.toDouble();
    advance();
    return true;
  }

  bool _eatControlEscape() => switch (current) {
    $t => eatValue($tab),
    $n => eatValue($lf),
    $v => eatValue($vt),
    $f => eatValue($ff),
    $r => eatValue($cr),
    _ => false,
  };

  bool _eatControlLetterEscape() {
    final start = pos;
    if (eat($c)) {
      if (isControlLetter(current)) return eatValue(current % 0x20);
      pos = start;
    }
    return false;
  }

  bool _eatZero() => current == $0 && !isDecimalDigit(lookahead) && eatValue(0);

  bool _eatHexEscapeSequence() {
    final start = pos;
    if (eat($x)) {
      if (_eatFixedHexDigits(2)) return true;
      if (switchU) raise('Invalid escape');
      pos = start;
    }
    return false;
  }

  bool _eatUnicodeEscape({required bool forceU}) {
    final start = pos;
    final unicode = forceU || switchU;
    if (!eat($u)) return false;
    if (_eatFixedHexDigits(4)) {
      if (unicode) _eatTrailSurrogate(lastIntValue);
      return true;
    }
    if (unicode) {
      if (eat($openBrace) && _eatHexDigits() && eat($closeBrace) && lastIntValue <= 0x10ffff) return true;
      raise('Invalid unicode escape');
    }
    pos = start;
    return false;
  }

  /// Joins the [lead] surrogate just read with an escape for the trail surrogate, if one follows.
  void _eatTrailSurrogate(double lead) {
    if (lead < 0xd800 || lead > 0xdbff) return;
    final leadEnd = pos;
    if (eat($backslash) && eat($u) && _eatFixedHexDigits(4) && lastIntValue >= 0xdc00 && lastIntValue <= 0xdfff) {
      lastIntValue = (lead - 0xd800) * 0x400 + (lastIntValue - 0xdc00) + 0x10000;
    } else {
      pos = leadEnd;
      lastIntValue = lead;
    }
  }

  bool _eatLegacyOctalEscape() {
    if (!_eatOctalDigit()) return false;
    final n1 = lastIntValue;
    if (_eatOctalDigit()) {
      final n2 = lastIntValue;
      lastIntValue = n1 <= 3 && _eatOctalDigit() ? n1 * 64 + n2 * 8 + lastIntValue : n1 * 8 + n2;
    } else {
      lastIntValue = n1;
    }
    return true;
  }

  bool _eatIdentityEscape() {
    final code = current;
    final allowed = switchU
        ? _isSyntaxCharacter(code) || code == $slash
        : code != endOfInput && code != $c && (!_switchN || code != $k);
    return allowed && eatValue(code);
  }

  // Digits

  bool _eatDigits(int radix) {
    final start = pos;
    lastIntValue = 0;
    for (var digit = _digitValue(current, radix); digit >= 0; digit = _digitValue(current, radix)) {
      lastIntValue = radix * lastIntValue + digit;
      advance();
    }
    return pos != start;
  }

  bool _eatDecimalDigits() => _eatDigits(10);

  bool _eatHexDigits() => _eatDigits(16);

  bool _eatOctalDigit() {
    final digit = _digitValue(current, 8);
    return digit >= 0 && eatValue(digit);
  }

  bool _eatFixedHexDigits(int length) {
    final start = pos;
    lastIntValue = 0;
    for (var i = 0; i < length; i++) {
      final digit = _digitValue(current, 16);
      if (digit < 0) {
        pos = start;
        return false;
      }
      lastIntValue = 16 * lastIntValue + digit;
      advance();
    }
    return true;
  }
}

/// The value of a digit, or -1.
int _digitValue(int code, int radix) {
  final digit = switch (code) {
    >= $0 && <= $9 => code - $0,
    >= $a && <= $f => code - $a + 10,
    >= $A && <= $F => code - $A + 10,
    _ => -1,
  };
  return digit < radix ? digit : -1;
}

bool isOneOf(int code, String chars) => code != endOfInput && chars.contains(String.fromCharCode(code));

bool _isSyntaxCharacter(int code) => isOneOf(code, r'$()*+.?[\]^{|}');

bool isControlLetter(int code) => code >= $A && code <= $Z || code >= $a && code <= $z;

bool isDecimalDigit(int code) => code >= $0 && code <= $9;
