/// The value of a cell is a [String], a [double], or null for an undefined value.
typedef Cell = Object?;

/// Marks a cache slot that has not been filled yet. It never leaves the caches.
const Object unset = _Unset();

final class _Unset {
  const _Unset();
}

/// A cache with one empty slot per column.
List<Cell> slots(int count) => List.filled(count, unset);

/// `String(value)`
String cellToString(Cell value) => switch (value) {
      String text => text,
      double number => number.toString(),
      _ => 'undefined',
    };

/// `Number(value)`, NaN for a value that is not a number.
double cellToNumber(Cell value) => switch (value) {
      double number => number,
      String text => double.tryParse(text) ?? double.nan,
      _ => double.nan,
    };
