// The built-in sorting functions, in ascending order.

import 'cell.dart';
import 'row.dart';

int _compareNumbers(double a, double b) => a == b ? 0 : (a > b ? 1 : -1);

int _compareBasic(Cell a, Cell b) {
  if (a is double && b is double) return _compareNumbers(a, b);
  if (a is String && b is String) return a.compareTo(b);
  return a == null && b == null ? 0 : -1;
}

String _toString(Cell value) {
  if (value is String) return value;
  return value is double && value.isFinite ? value.toString() : '';
}

bool _isDigit(int code) => (code ^ 48) <= 9;

/// `parseInt` of a run of digits
double _parseDigits(String text, int start, int end) => double.parse(text.substring(start, end));

int _countRemainingChunks(String text, int index) {
  var count = 0;
  // The first character always starts a chunk.
  bool? wasDigit = index > 0 ? _isDigit(text.codeUnitAt(index - 1)) : null;
  for (; index < text.length; index++) {
    final digit = _isDigit(text.codeUnitAt(index));
    if (digit != wasDigit) {
      count++;
    } else if (count == 0) {
      return 1;
    }
    wasDigit = digit;
  }
  return count;
}

/// Compares runs of digits as numbers and the other characters one by one.
int _compareChunks(String a, String b, {required bool ignoreCase}) {
  final aLength = a.length;
  final bLength = b.length;
  var ai = 0;
  var bi = 0;
  while (ai < aLength && bi < bLength) {
    var ac = a.codeUnitAt(ai);
    var bc = b.codeUnitAt(bi);
    if (!_isDigit(ac)) {
      if (ac != bc || ac == 931) {
        if (_isDigit(bc)) return ai > 0 ? 1 : -1;
        if (ignoreCase) {
          if (ac > 127 || bc > 127) {
            return _compareChunks(a.toLowerCase(), b.toLowerCase(), ignoreCase: false);
          }
          if (ac > 64 && ac < 91) ac += 32;
          if (bc > 64 && bc < 91) bc += 32;
        }
        if (ac != bc) return ac > bc ? 1 : -1;
      }
      ai++;
      bi++;
      continue;
    }
    if (!_isDigit(bc)) return ai > 0 ? -1 : 1;
    final aStart = ai;
    final bStart = bi;
    var aNumber = (ac - 48).toDouble();
    var bNumber = (bc - 48).toDouble();
    while (++ai < aLength && _isDigit(ac = a.codeUnitAt(ai))) {
      aNumber = aNumber * 10 + (ac - 48);
    }
    while (++bi < bLength && _isDigit(bc = b.codeUnitAt(bi))) {
      bNumber = bNumber * 10 + (bc - 48);
    }
    if (aNumber >= 1e15) aNumber = _parseDigits(a, aStart, ai);
    if (bNumber >= 1e15) bNumber = _parseDigits(b, bStart, bi);
    if (aNumber != bNumber) return aNumber > bNumber ? 1 : -1;
  }
  return _countRemainingChunks(a, ai) - _countRemainingChunks(b, bi);
}

bool _isSafeIndex(double number) =>
    number >= 0 && number <= 9007199254740991 && number == number.floorToDouble();

int _compareAlphanumeric(Cell a, Cell b) {
  if (a is double && b is double && _isSafeIndex(a) && _isSafeIndex(b)) return _compareNumbers(a, b);
  return _compareChunks(_toString(a), _toString(b), ignoreCase: true);
}

/// Compares two rows by a column with the column's sorting function.
int compareByColumn(Row rowA, Row rowB, Column column) {
  final a = rowA.getValue(column);
  final b = rowB.getValue(column);
  return switch (column.sortFn) {
    SortFn.text => _toString(a).toLowerCase().compareTo(_toString(b).toLowerCase()),
    SortFn.alphanumeric => _compareAlphanumeric(a, b),
    SortFn.basic => _compareBasic(a, b),
  };
}
