/// command-score: how well a typed text matches a command.
library;

import 'dart:math';

const _continueMatch = 1.0;
const _spaceWordJump = 0.9;
const _nonSpaceWordJump = 0.8;
const _characterJump = 0.17;
const _transposition = 0.1;
const _skipped = 0.999;
const _caseMismatch = 0.9999;
const _notComplete = 0.99;

final _gap = RegExp(r'[\\/_+.#"@\[({&]');
final _space = RegExp(r'[\s-]');

String _formatInput(String text) => text.toLowerCase().replaceAll(_space, ' ');

/// The character at [index], or nothing outside the text.
String _charAt(String text, int index) => index >= 0 && index < text.length ? text[index] : '';

double commandScore(String text, String query, List<String> aliases) {
  final full = aliases.isEmpty ? text : '$text ${aliases.join(' ')}';
  return _Matcher(full, query)._score(0, 0);
}

class _Matcher {
  _Matcher(this._text, this._query) : _lowerText = _formatInput(_text), _lowerQuery = _formatInput(_query);

  final String _text;
  final String _query;
  final String _lowerText;
  final String _lowerQuery;
  final _results = <String, double>{};

  double _penalty(int from, int skippedCount) => from > 0 ? pow(_skipped, skippedCount).toDouble() : 1;

  /// How many characters between [from] and [to] match [pattern]. Lower-case text can be longer.
  int _count(int from, int to, RegExp pattern) =>
      from >= _text.length ? 0 : pattern.allMatches(_text.substring(from, min(to, _text.length))).length;

  /// The score of a match at [index] after a jump from [from].
  double _jump(double score, int from, int index) {
    if (index == from) return score * _continueMatch;
    final before = _charAt(_text, index - 1);
    if (_gap.hasMatch(before)) return score * _nonSpaceWordJump * _penalty(from, _count(from, index - 1, _gap));
    if (_space.hasMatch(before)) return score * _spaceWordJump * _penalty(from, _count(from, index - 1, _space));
    return score * _characterJump * _penalty(from, index - from);
  }

  double _score(int from, int at) {
    if (at == _query.length) return from == _text.length ? _continueMatch : _notComplete;
    final key = '$from,$at';
    if (_results[key] case final known?) return known;

    final wanted = _charAt(_lowerQuery, at);
    if (wanted.isEmpty) return 0;
    final after = _charAt(_lowerQuery, at + 1);
    var highScore = 0.0;
    var index = _lowerText.indexOf(wanted, from);
    while (index >= 0) {
      var score = _score(index + 1, at + 1);
      if (score > highScore) {
        score = _jump(score, from, index);
        if (_charAt(_text, index) != _charAt(_query, at)) score *= _caseMismatch;
      }
      final before = _charAt(_lowerText, index - 1);
      if ((score < _transposition && before == after) || (after == wanted && before != wanted)) {
        final transposed = _score(index + 1, at + 2) * _transposition;
        if (transposed > score) score = transposed;
      }
      if (score > highScore) highScore = score;
      index = _lowerText.indexOf(wanted, index + 1);
    }
    _results[key] = highScore;
    return highScore;
  }
}
