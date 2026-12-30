import 'dart:math';
import 'dart:typed_data';

/// Parameters and sub-parameters kept per sequence; more are ignored.
const _maxLength = 32;
const _maxValue = 0x7fffffff;

/// The numeric parameters of a sequence; -1 stands for an empty sub-parameter.
class Params {
  final _params = Int32List(_maxLength);
  int _length = 0;
  final _subParams = Int32List(_maxLength);
  int _subParamsLength = 0;

  /// Start and end of the sub-parameters of each parameter.
  final _subParamsStart = Uint8List(_maxLength);
  final _subParamsEnd = Uint8List(_maxLength);
  bool _rejectDigits = false;
  bool _rejectSubDigits = false;
  bool _digitIsSub = false;

  int get length => _length;

  int operator [](int index) => _params[index];

  /// The first parameter, with 0 read as 1.
  int get count => max(_params[0], 1);

  Int32List? subParams(int index) {
    final start = _subParamsStart[index];
    final end = _subParamsEnd[index];
    return end > start ? Int32List.sublistView(_subParams, start, end) : null;
  }

  Params clone() => Params()
    .._params.setAll(0, _params)
    .._length = _length
    .._subParams.setAll(0, _subParams)
    .._subParamsLength = _subParamsLength
    .._subParamsStart.setAll(0, _subParamsStart)
    .._subParamsEnd.setAll(0, _subParamsEnd);

  /// Zero default mode: the first parameter is 0 until digits arrive.
  void reset() {
    _length = 0;
    _subParamsLength = 0;
    _rejectDigits = false;
    _rejectSubDigits = false;
    _digitIsSub = false;
    addParam(0);
  }

  void addParam(int value) {
    _digitIsSub = false;
    if (_length >= _maxLength) {
      _rejectDigits = true;
      return;
    }
    _subParamsStart[_length] = _subParamsLength;
    _subParamsEnd[_length] = _subParamsLength;
    _params[_length++] = value;
  }

  void addSubParam(int value) {
    _digitIsSub = true;
    if (_length == 0) return;
    if (_rejectDigits || _subParamsLength >= _maxLength) {
      _rejectSubDigits = true;
      return;
    }
    _subParams[_subParamsLength++] = value;
    _subParamsEnd[_length - 1]++;
  }

  void addDigit(int digit) {
    final length = _digitIsSub ? _subParamsLength : _length;
    if (_rejectDigits || length == 0 || (_digitIsSub && _rejectSubDigits)) return;
    final store = _digitIsSub ? _subParams : _params;
    final current = store[length - 1];
    store[length - 1] = current == -1 ? digit : min(current * 10 + digit, _maxValue);
  }
}
