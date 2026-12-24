// The row models. Each function computes one model from its inputs; Table memoises them.

import 'cell.dart';
import 'filter_fns.dart';
import 'row.dart';
import 'sort_fns.dart';

final class RowModel {
  final List<Row> rows;
  final List<Row> flatRows;
  final Map<String, Row> rowsById;

  RowModel(this.rows, this.flatRows, this.rowsById);
}

typedef ColumnSort = ({String id, bool desc});
typedef ColumnFilter = ({String id, FilterValue value});
typedef Pagination = ({int pageIndex, int pageSize});

/// The expanded rows: all of them, or those with an id in [ids].
final class Expanded {
  final Map<String, bool>? ids;

  const Expanded.all() : ids = null;
  Expanded.rows(Map<String, bool> this.ids);

  bool get isEmpty => ids?.isEmpty ?? false;

  bool contains(Row row) {
    final ids = this.ids;
    return ids == null || (ids[row.id] ?? false);
  }
}

typedef GetColumn = Column? Function(String id);

RowModel createCoreRowModel(int columnCount, List<List<Cell>> data) {
  final rows = <Row>[];
  final flatRows = <Row>[];
  final rowsById = <String, Row>{};
  for (var i = 0; i < data.length; i++) {
    final row = Row(columnCount, i.toString(), data[i], i, 0, null);
    flatRows.add(row);
    rowsById[row.id] = row;
    rows.add(row);
  }
  return RowModel(rows, flatRows, rowsById);
}

// Filtering

final class _ResolvedFilter {
  final Column column;
  final FilterFn filterFn;
  final FilterValue value;

  _ResolvedFilter(this.column, this.filterFn, FilterValue value)
      : value = resolveFilterValue(filterFn, value);
}

const _maxLeafRowFilterDepth = 100;

void _resetFilters(Row row, int columnCount) {
  row.columnFilters = Row.filterSlots(columnCount);
  row.columnFiltersMeta = slots(columnCount);
}

/// [leafColumns] are the columns in display order.
RowModel createFilteredRowModel(RowModel rowModel, List<ColumnFilter> columnFilters,
    String? globalFilter, List<Column> leafColumns, GetColumn getColumn) {
  final columnCount = leafColumns.length;
  final flatRows = rowModel.flatRows;
  final hasGlobalFilter = globalFilter != null && globalFilter.isNotEmpty;
  if (rowModel.rows.isEmpty || (columnFilters.isEmpty && !hasGlobalFilter)) {
    for (var i = 0; i < flatRows.length; i++) {
      _resetFilters(flatRows[i], columnCount);
    }
    return rowModel;
  }

  final resolvedColumnFilters = <_ResolvedFilter>[];
  final filterableSlots = <int>[];
  for (final (:id, :value) in columnFilters) {
    final column = getColumn(id);
    if (column == null) continue;
    resolvedColumnFilters.add(_ResolvedFilter(column, column.filterFn, value));
    filterableSlots.add(column.index);
  }
  final resolvedGlobalFilters = <_ResolvedFilter>[];
  final globalSlot = columnCount;
  if (hasGlobalFilter) {
    for (final column in leafColumns) {
      if (!column.enableGlobalFilter) continue;
      resolvedGlobalFilters
          .add(_ResolvedFilter(column, FilterFn.includesString, Search(globalFilter)));
    }
    if (resolvedGlobalFilters.isNotEmpty) filterableSlots.add(globalSlot);
  }

  for (var i = 0; i < flatRows.length; i++) {
    final row = flatRows[i];
    _resetFilters(row, columnCount);
    for (var j = 0; j < resolvedColumnFilters.length; j++) {
      final filter = resolvedColumnFilters[j];
      row.columnFilters[filter.column.index] =
          testFilter(filter.filterFn, row, filter.column, filter.value);
    }
    if (resolvedGlobalFilters.isNotEmpty) {
      var passes = false;
      for (var j = 0; j < resolvedGlobalFilters.length && !passes; j++) {
        final filter = resolvedGlobalFilters[j];
        passes = testFilter(filter.filterFn, row, filter.column, filter.value);
      }
      row.columnFilters[globalSlot] = passes;
    }
  }

  bool filterRow(Row row) {
    for (var i = 0; i < filterableSlots.length; i++) {
      if (row.columnFilters[filterableSlots[i]] == false) return false;
    }
    return true;
  }

  return _filterRowModelFromRoot(rowModel.rows, filterRow, columnCount);
}

RowModel _filterRowModelFromRoot(
    List<Row> rowsToFilter, bool Function(Row) filterRow, int columnCount) {
  final flatRows = <Row>[];
  final rowsById = <String, Row>{};
  List<Row> recurse(List<Row> rows, int depth) {
    final filteredRows = <Row>[];
    for (var i = 0; i < rows.length; i++) {
      final row = rows[i];
      if (!filterRow(row)) continue;
      if (row.subRows.isNotEmpty && depth < _maxLeafRowFilterDepth) {
        final newRow =
            Row(columnCount, row.id, row.original, row.index, row.depth, row.parentId)
              ..columnFilters = row.columnFilters
              ..columnFiltersMeta = row.columnFiltersMeta;
        filteredRows.add(newRow);
        flatRows.add(newRow);
        rowsById[newRow.id] = newRow;
        newRow.subRows = recurse(row.subRows, depth + 1);
      } else {
        filteredRows.add(row);
        flatRows.add(row);
        rowsById[row.id] = row;
        if (row.subRows.isNotEmpty) _addSubRowsToFlatArrays(row.subRows, flatRows, rowsById);
      }
    }
    return filteredRows;
  }

  return RowModel(recurse(rowsToFilter, 0), flatRows, rowsById);
}

void _addSubRowsToFlatArrays(List<Row> subRows, List<Row> flatRows, Map<String, Row> rowsById) {
  for (final row in subRows) {
    flatRows.add(row);
    rowsById[row.id] = row;
    if (row.subRows.isNotEmpty) _addSubRowsToFlatArrays(row.subRows, flatRows, rowsById);
  }
}

// Grouping

final class _GroupRows {
  final String id;
  final List<Row> rows;
  bool hasSubRows = false;

  _GroupRows(this.id, this.rows);
}

void _resetRowRelationships(List<Row> rows, int depth, String? parentId) {
  for (var i = 0; i < rows.length; i++) {
    final row = rows[i];
    row.depth = depth;
    row.parentId = parentId;
    if (row.subRows.isNotEmpty) _resetRowRelationships(row.subRows, depth + 1, row.id);
  }
}

/// Appends the leaf rows below [rows].
void _collectLeafRows(List<Row> rows, List<Row> result) {
  for (final row in rows) {
    if (row.subRows.isNotEmpty) {
      _collectLeafRows(row.subRows, result);
    } else {
      result.add(row);
    }
  }
}

RowModel createGroupedRowModel(
    List<String> grouping, RowModel rowModel, int columnCount, GetColumn getColumn) {
  if (rowModel.rows.isEmpty || grouping.isEmpty) {
    _resetRowRelationships(rowModel.rows, 0, null);
    return rowModel;
  }
  final existingGrouping = [for (final id in grouping) ?getColumn(id)];
  final grouper = _Grouper(existingGrouping, rowModel, columnCount);
  final rows = grouper.groupUpRecursively(rowModel.rows, 0, null);
  return RowModel(rows, grouper.flatRows, grouper.rowsById);
}

final class _Grouper {
  final List<Column> grouping;
  final RowModel rowModel;
  final int columnCount;
  final List<Row> flatRows = [];
  final Map<String, Row> rowsById = {};

  /// Whether the rows of the first level are the source rows in order, ungrouped and complete.
  bool indexed = true;

  _Grouper(this.grouping, this.rowModel, this.columnCount);

  List<Row> appendRows(List<Row> rows, int depth, String? parentId, List<Row>? leaves) {
    for (var i = 0; i < rows.length; i++) {
      final row = rows[i];
      row.depth = depth;
      if (parentId != null) row.parentId = parentId;
      flatRows.add(row);
      rowsById[row.id] = row;
      if (row.subRows.isNotEmpty) {
        row.subRows = appendRows(row.subRows, depth + 1, null, leaves);
      } else {
        leaves?.add(row);
      }
    }
    return rows.sublist(0);
  }

  List<Row> groupUpRecursively(List<Row> rows, int depth, String? parentId) {
    if (depth >= grouping.length) return appendRows(rows, depth, null, null);
    final column = grouping[depth];
    final last = depth + 1 == grouping.length;
    final groups = <String, _GroupRows>{};
    final sourceIndex = rowModel.rowsById;
    for (var i = 0; i < rows.length; i++) {
      final row = rows[i];
      if (depth == 0 && indexed) {
        final id = i.toString();
        if (identical(sourceIndex[id], row)) {
          rowsById[id] = row;
        } else {
          indexed = false;
        }
      }
      final key = cellToString(row.getValue(column));
      var group = groups[key];
      if (group == null) {
        final id = '${column.id}:$key';
        group = _GroupRows(parentId != null ? '$parentId>$id' : id, [row]);
        groups[key] = group;
      } else {
        group.rows.add(row);
      }
      if (row.subRows.isNotEmpty) {
        group.hasSubRows = true;
        indexed = false;
      }
    }

    final groupRows = <Row>[];
    groups.forEach((groupingValue, group) {
      final id = group.id;
      final groupedRows = group.rows;
      final flatIndex = flatRows.length;
      // A placeholder until the group's own row exists.
      flatRows.add(groupedRows[0]);
      var leafRows = groupedRows;
      List<Row> subRows;
      if (!last) {
        subRows = groupUpRecursively(groupedRows, depth + 1, id);
        if (group.hasSubRows) _collectLeafRows(groupedRows, leafRows = []);
      } else if (indexed) {
        subRows = groupedRows.sublist(0);
        for (var i = 0; i < groupedRows.length; i++) {
          final row = groupedRows[i];
          row.depth = depth + 1;
          row.parentId = id;
          flatRows.add(row);
        }
      } else {
        final leaves = group.hasSubRows ? <Row>[] : null;
        subRows = appendRows(groupedRows, depth + 1, id, leaves);
        if (leaves != null) leafRows = leaves;
      }
      final row = Row(columnCount, id, leafRows[0].original, groupRows.length, depth, parentId);
      row.subRows = subRows;
      row.group = Group(
          column, groupingValue, leafRows, grouping, depth, groupedRows, subRows, row.valuesCache);
      flatRows[flatIndex] = row;
      rowsById[id] = row;
      groupRows.add(row);
    });
    return groupRows;
  }
}

// Sorting

final class _ResolvedSort {
  final Column column;
  final bool desc;

  _ResolvedSort(this.column, this.desc);
}

int _compareRows(List<_ResolvedSort> sorting, Row rowA, Row rowB) {
  for (var i = 0; i < sorting.length; i++) {
    final entry = sorting[i];
    final column = entry.column;
    final sortUndefined = column.sortUndefined;
    var order = 0;
    if (sortUndefined != 0) {
      final aUndefined = rowA.getValue(column) == null;
      final bUndefined = rowB.getValue(column) == null;
      if (aUndefined && bUndefined) continue;
      if (aUndefined || bUndefined) order = aUndefined ? sortUndefined : -sortUndefined;
    }
    if (order == 0) order = compareByColumn(rowA, rowB, column);
    if (order != 0) {
      if (entry.desc) order = -order;
      return column.invertSorting ? -order : order;
    }
  }
  return rowA.index - rowB.index;
}

RowModel createSortedRowModel(List<ColumnSort> sorting, RowModel rowModel, GetColumn getColumn) {
  final resolvedSorting = <_ResolvedSort>[];
  for (final (:id, :desc) in sorting) {
    final column = getColumn(id);
    if (column != null) resolvedSorting.add(_ResolvedSort(column, desc));
  }
  if (rowModel.rows.isEmpty || resolvedSorting.isEmpty) return rowModel;

  final flatRows = <Row>[];

  /// Returns the sorted rows, or [rows] itself when no row moved or changed.
  List<Row> sortData(List<Row> rows) {
    final sortedData = rows.sublist(0);
    _stableSort(sortedData, resolvedSorting);
    var changed = false;
    for (var i = 0; i < sortedData.length; i++) {
      final row = sortedData[i];
      if (!identical(row, rows[i])) changed = true;
      final flatIndex = flatRows.length;
      flatRows.add(row);
      if (row.subRows.isNotEmpty) {
        final sortedSubRows = sortData(row.subRows);
        if (!identical(sortedSubRows, row.subRows)) {
          final cloned = Row.withSubRows(row, sortedSubRows);
          sortedData[i] = cloned;
          flatRows[flatIndex] = cloned;
          changed = true;
        }
      }
    }
    return changed ? sortedData : rows;
  }

  return RowModel(sortData(rowModel.rows), flatRows, rowModel.rowsById);
}

/// Sorts [rows] in place. List.sort is not stable and Array.prototype.sort is: insertion sort for
/// short lists, else a merge sort of the halves.
void _stableSort(List<Row> rows, List<_ResolvedSort> sorting) {
  if (rows.length > 1) _mergeSort(rows, sorting, 0, rows.length, List.filled(rows.length, rows[0]));
}

void _mergeSort(List<Row> rows, List<_ResolvedSort> sorting, int start, int end, List<Row> buffer) {
  if (end - start <= 10) {
    for (var i = start + 1; i < end; i++) {
      final row = rows[i];
      var j = i;
      while (j > start && _compareRows(sorting, rows[j - 1], row) > 0) {
        rows[j] = rows[j - 1];
        j--;
      }
      rows[j] = row;
    }
    return;
  }
  final middle = (start + end) ~/ 2;
  _mergeSort(rows, sorting, start, middle, buffer);
  _mergeSort(rows, sorting, middle, end, buffer);
  if (_compareRows(sorting, rows[middle - 1], rows[middle]) <= 0) return;
  for (var i = start; i < middle; i++) {
    buffer[i] = rows[i];
  }
  var left = start;
  var right = middle;
  var target = start;
  while (left < middle && right < end) {
    if (_compareRows(sorting, buffer[left], rows[right]) <= 0) {
      rows[target++] = buffer[left++];
    } else {
      rows[target++] = rows[right++];
    }
  }
  while (left < middle) {
    rows[target++] = buffer[left++];
  }
}

// Expanding

RowModel createExpandedRowModel(Expanded expanded, RowModel rowModel) {
  if (rowModel.rows.isEmpty || expanded.isEmpty) return rowModel;
  final rows = <Row>[];
  void handleRow(Row row) {
    rows.add(row);
    if (row.subRows.isNotEmpty && expanded.contains(row)) row.subRows.forEach(handleRow);
  }

  rowModel.rows.forEach(handleRow);
  return RowModel(rows, rowModel.flatRows, rowModel.rowsById);
}

// Pagination

RowModel createPaginatedRowModel(RowModel rowModel, Pagination pagination) {
  final length = rowModel.rows.length;
  if (length == 0) return rowModel;
  final (:pageIndex, :pageSize) = pagination;
  final start = pageSize * pageIndex;
  final end = start + pageSize;
  final rows = rowModel.rows.sublist(start < length ? start : length, end < length ? end : length);
  final flatRows = <Row>[];
  final seen = <String>{};
  void handleRow(Row row) {
    if (!seen.add(row.id)) return;
    flatRows.add(row);
    if (row.subRows.isNotEmpty) row.subRows.forEach(handleRow);
  }

  rows.forEach(handleRow);
  return RowModel(rows, flatRows, rowModel.rowsById);
}
