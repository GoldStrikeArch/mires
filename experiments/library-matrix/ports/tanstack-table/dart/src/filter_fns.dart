// The built-in filter functions with their resolvers.

import 'cell.dart';
import 'row.dart';

sealed class FilterValue {
  const FilterValue();

  /// Whether a filter with this value does nothing and is not kept in the state.
  bool get autoRemove;
}

final class Search extends FilterValue {
  final String text;

  const Search(this.text);

  @override
  bool get autoRemove => text.isEmpty;

  @override
  bool operator ==(Object other) => other is Search && other.text == text;

  @override
  int get hashCode => text.hashCode;
}

final class Range extends FilterValue {
  final double min;
  final double max;

  const Range(this.min, this.max);

  @override
  bool get autoRemove => false;

  @override
  bool operator ==(Object other) => other is Range && other.min == min && other.max == max;

  @override
  int get hashCode => Object.hash(min, max);
}

/// Normalises a filter value once, before any row is tested.
FilterValue resolveFilterValue(FilterFn filterFn, FilterValue value) {
  if (filterFn == FilterFn.inNumberRange) {
    if (value is! Range) return value;
    final min = value.min.isNaN ? double.negativeInfinity : value.min;
    final max = value.max.isNaN ? double.infinity : value.max;
    return min > max ? Range(max, min) : Range(min, max);
  }
  return value is Search ? Search(value.text.toLowerCase()) : value;
}

bool testFilter(FilterFn filterFn, Row row, Column column, FilterValue filterValue) {
  final value = row.getValue(column);
  if (filterFn == FilterFn.inNumberRange) {
    return filterValue is Range &&
        value is double &&
        !value.isNaN &&
        value >= filterValue.min &&
        value <= filterValue.max;
  }
  if (value == null || filterValue is! Search) return false;
  final text = cellToString(value).toLowerCase();
  return switch (filterFn) {
    FilterFn.includesString => text.contains(filterValue.text),
    FilterFn.startsWith => text.startsWith(filterValue.text),
    FilterFn.equalsString => text == filterValue.text,
    FilterFn.inNumberRange => false,
  };
}
