// Columns, rows and `row.getValue`, with the aggregation functions that a group row's values need.

import 'cell.dart';

enum SortFn { text, alphanumeric, basic }

enum FilterFn { includesString, startsWith, equalsString, inNumberRange }

enum AggregationFn { sum, mean, median, max, count, uniqueCount, first }

/// A column definition. [index] is its slot in the data rows and in the caches.
final class Column {
  final int index;
  final String id;
  final SortFn sortFn;

  /// The order of an undefined value against a defined one, 0 to leave it to [sortFn].
  final int sortUndefined;
  final bool invertSorting;
  final FilterFn filterFn;
  final AggregationFn aggregationFn;
  final bool enableGlobalFilter;

  const Column(this.index, this.id,
      {required this.sortFn,
      required this.filterFn,
      required this.aggregationFn,
      required this.enableGlobalFilter,
      this.sortUndefined = 1,
      this.invertSorting = false});
}

final class Row {
  final String id;
  final int index;
  final List<Cell> original;
  int depth;
  String? parentId;
  List<Row> subRows;
  final List<Cell> valuesCache;
  final List<List<Cell>?> uniqueValuesCache;
  final List<Cell> groupingValuesCache;

  /// Whether the row passes each column's filter, and the global filter in the last slot.
  List<bool?> columnFilters;
  List<Cell> columnFiltersMeta;
  Group? group;

  Row(int columnCount, this.id, this.original, this.index, this.depth, this.parentId)
      : subRows = [],
        valuesCache = slots(columnCount),
        uniqueValuesCache = List.filled(columnCount, null),
        groupingValuesCache = slots(columnCount),
        columnFilters = filterSlots(columnCount),
        columnFiltersMeta = slots(columnCount);

  /// A copy with other sub-rows, which shares everything else.
  Row.withSubRows(Row row, this.subRows)
      : id = row.id,
        index = row.index,
        original = row.original,
        depth = row.depth,
        parentId = row.parentId,
        valuesCache = row.valuesCache,
        uniqueValuesCache = row.uniqueValuesCache,
        groupingValuesCache = row.groupingValuesCache,
        columnFilters = row.columnFilters,
        columnFiltersMeta = row.columnFiltersMeta,
        group = row.group;

  static List<bool?> filterSlots(int columnCount) => List.filled(columnCount + 1, null);

  Cell getValue(Column column) {
    final group = this.group;
    if (group != null) return group.getValue(column);
    final value = valuesCache[column.index];
    if (!identical(value, unset)) return value;
    return valuesCache[column.index] = original[column.index];
  }
}

/// What makes a row a group. A sorted clone of the row shares it.
final class Group {
  final Column groupingColumn;
  final String groupingValue;
  final List<Row> leafRows;
  final List<Column> _grouping;
  final int _depth;

  /// The rows of the group before the next level of grouping.
  final List<Row> _rows;

  /// The sub-rows as grouped, not as sorted.
  final List<Row> _subRows;
  final List<Cell> _valuesCache;
  List<Cell>? _aggregationValuesCache;

  Group(this.groupingColumn, this.groupingValue, this.leafRows, this._grouping, this._depth,
      this._rows, this._subRows, this._valuesCache);

  Cell getValue(Column column) {
    final groupingIndex = _groupingIndex(column);
    if (groupingIndex != -1 && groupingIndex <= _depth) {
      final value = _valuesCache[column.index];
      if (!identical(value, unset)) return value;
      return _valuesCache[column.index] = _rows[0].getValue(column);
    }
    final cache = _aggregationValuesCache ??= slots(_valuesCache.length);
    final value = cache[column.index];
    if (!identical(value, unset)) return value;
    return cache[column.index] = _aggregate(column);
  }

  int _groupingIndex(Column column) {
    for (var i = 0; i < _grouping.length; i++) {
      if (_grouping[i].index == column.index) return i;
    }
    return -1;
  }

  Cell _aggregate(Column column) {
    switch (column.aggregationFn) {
      case AggregationFn.sum:
        return _canMerge(column) ? _sumResults(_subRowResults(column)) : _sum(column);
      case AggregationFn.mean:
        return _mean(column);
      case AggregationFn.median:
        return _medianOfRows(column);
      case AggregationFn.max:
        return _canMerge(column) ? _maxResult(_subRowResults(column)) : _max(column);
      case AggregationFn.count:
        return _canMerge(column) ? _sumResults(_subRowResults(column)) : _rows.length.toDouble();
      case AggregationFn.uniqueCount:
        return _uniqueCount(column);
      case AggregationFn.first:
        if (_canMerge(column)) return _subRowResults(column)[0];
        return _rows.isEmpty ? null : _rows[0].getValue(column);
    }
  }

  /// Whether the sub-rows are groups by another column, whose own results can be merged.
  bool _canMerge(Column column) {
    for (var i = 0; i < _subRows.length; i++) {
      final group = _subRows[i].group;
      if (group == null || group.groupingColumn.index == column.index) return false;
    }
    return _subRows.isNotEmpty;
  }

  List<Cell> _subRowResults(Column column) {
    final results = <Cell>[];
    for (var i = 0; i < _subRows.length; i++) {
      results.add(_subRows[i].getValue(column));
    }
    return results;
  }

  double _sum(Column column) {
    var sum = 0.0;
    for (var i = 0; i < _rows.length; i++) {
      final value = _rows[i].getValue(column);
      if (value is double) sum += value;
    }
    return sum;
  }

  double? _mean(Column column) {
    var count = 0;
    var sum = 0.0;
    for (var i = 0; i < _rows.length; i++) {
      final value = _rows[i].getValue(column);
      if (value == null) continue;
      final number = cellToNumber(value);
      if (!number.isNaN) {
        count++;
        sum += number;
      }
    }
    return count > 0 ? sum / count : null;
  }

  double? _medianOfRows(Column column) {
    final values = <double>[];
    for (var i = 0; i < _rows.length; i++) {
      final value = _rows[i].getValue(column);
      if (value is double) values.add(value);
    }
    return values.isEmpty ? null : _median(values);
  }

  Cell _max(Column column) {
    Cell max;
    for (var i = 0; i < _rows.length; i++) {
      max = _larger(max, _rows[i].getValue(column));
    }
    return max;
  }

  double _uniqueCount(Column column) {
    final values = <Cell>{};
    for (var i = 0; i < _rows.length; i++) {
      values.add(_rows[i].getValue(column));
    }
    return values.length.toDouble();
  }
}

/// The larger of a running maximum and a value; only numbers count.
Cell _larger(Cell max, Cell value) =>
    value is double && !(max is double && value <= max) ? value : max;

Cell _maxResult(List<Cell> results) {
  Cell max;
  for (var i = 0; i < results.length; i++) {
    max = _larger(max, results[i]);
  }
  return max;
}

double _sumResults(List<Cell> results) {
  var sum = 0.0;
  for (var i = 0; i < results.length; i++) {
    final value = results[i];
    if (value is double) sum += value;
  }
  return sum;
}

/// The bounded quickselect.
double _median(List<double> values) {
  final length = values.length;
  final mid = length ~/ 2;
  var left = 0;
  var right = length - 1;
  var budget = values.any((value) => value.isNaN) ? 0 : length * 8;
  while (left < right) {
    budget -= right - left + 1;
    if (budget < 0) {
      values.sort();
      return length.isOdd ? values[mid] : (values[mid - 1] + values[mid]) / 2;
    }
    final pivot = values[(left + right) ~/ 2];
    var i = left;
    var j = right;
    while (i <= j) {
      while (values[i] < pivot) {
        i++;
      }
      while (values[j] > pivot) {
        j--;
      }
      if (i <= j) {
        final temp = values[i];
        values[i++] = values[j];
        values[j--] = temp;
      }
    }
    if (mid <= j) {
      right = j;
    } else if (mid >= i) {
      left = i;
    } else {
      break;
    }
  }
  if (length.isOdd) return values[mid];
  var lower = values[0];
  for (var i = 1; i < mid; i++) {
    if (values[i] > lower) lower = values[i];
  }
  return (lower + values[mid]) / 2;
}
