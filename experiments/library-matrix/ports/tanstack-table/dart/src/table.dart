// The table: its state slices and the memoised pipeline of row models. A slice or a model is "the
// same" when it is the same object.

import 'cell.dart';
import 'filter_fns.dart';
import 'row.dart';
import 'row_models.dart';

/// The last result of a function and the inputs it came from.
final class _Memo<R extends Object> {
  Object? _a;
  Object? _b;
  Object? _c;
  R? _result;

  R call(Object? a, Object? b, Object? c, R Function() compute) {
    final result = _result;
    if (result != null && identical(_a, a) && identical(_b, b) && identical(_c, c)) return result;
    final next = compute();
    _a = a;
    _b = b;
    _c = c;
    _result = next;
    return next;
  }
}

Map<String, Column> _byId(List<Column> columns) => {for (final column in columns) column.id: column};

final class Table {
  final List<List<Cell>> data;
  final List<Column> columns;
  final Map<String, Column> _columnsById;

  List<ColumnSort> _sorting = [];
  List<ColumnFilter> _columnFilters = [];
  String? _globalFilter;
  List<String> _grouping = [];
  Expanded _expanded = Expanded.rows({});
  Pagination _pagination;

  final _leafColumns = _Memo<List<Column>>();
  final _leafColumnsById = _Memo<Map<String, Column>>();
  final _coreRowModel = _Memo<RowModel>();
  final _filteredRowModel = _Memo<RowModel>();
  final _groupedRowModel = _Memo<RowModel>();
  final _sortedRowModel = _Memo<RowModel>();
  final _expandedRowModel = _Memo<RowModel>();
  final _paginatedRowModel = _Memo<RowModel>();

  Table(this.data, this.columns, this._pagination) : _columnsById = _byId(columns);

  Column? getColumn(String id) => _columnsById[id];

  /// The leaf columns in display order: the grouped ones first.
  List<Column> getAllLeafColumns() {
    final grouping = _grouping;
    return _leafColumns(grouping, null, null, () {
      if (grouping.isEmpty) return columns;
      return [
        for (final id in grouping) ?getColumn(id),
        for (final column in columns)
          if (!grouping.contains(column.id)) column,
      ];
    });
  }

  Map<String, Column> getAllLeafColumnsById() {
    final leafColumns = getAllLeafColumns();
    return _leafColumnsById(leafColumns, null, null, () => _byId(leafColumns));
  }

  // Row models

  RowModel getCoreRowModel() =>
      _coreRowModel(data, null, null, () => createCoreRowModel(columns.length, data));

  RowModel getFilteredRowModel() {
    final rowModel = getCoreRowModel();
    return _filteredRowModel(
        rowModel,
        _columnFilters,
        _globalFilter,
        () => createFilteredRowModel(
            rowModel, _columnFilters, _globalFilter, getAllLeafColumns(), getColumn));
  }

  RowModel getGroupedRowModel() {
    final rowModel = getFilteredRowModel();
    return _groupedRowModel(_grouping, rowModel, null,
        () => createGroupedRowModel(_grouping, rowModel, columns.length, getColumn));
  }

  RowModel getSortedRowModel() {
    final rowModel = getGroupedRowModel();
    return _sortedRowModel(
        _sorting, rowModel, null, () => createSortedRowModel(_sorting, rowModel, getColumn));
  }

  RowModel getPrePaginatedRowModel() {
    final rowModel = getSortedRowModel();
    return _expandedRowModel(
        _expanded, rowModel, null, () => createExpandedRowModel(_expanded, rowModel));
  }

  RowModel getRowModel() {
    final rowModel = getPrePaginatedRowModel();
    return _paginatedRowModel(
        rowModel, _pagination, null, () => createPaginatedRowModel(rowModel, _pagination));
  }

  // Setters: a slice that is equal to the current one leaves the current one in place.

  void setSorting(List<ColumnSort> sorting) {
    if (!_sameItems(_sorting, sorting)) _sorting = sorting;
  }

  void setColumnFilters(List<ColumnFilter> Function(List<ColumnFilter>) updater) {
    final columnsById = getAllLeafColumnsById();
    final columnFilters = [
      for (final filter in updater(_columnFilters))
        if (!columnsById.containsKey(filter.id) || !filter.value.autoRemove) filter,
    ];
    if (!_sameItems(_columnFilters, columnFilters)) _columnFilters = columnFilters;
  }

  void setGlobalFilter(String? globalFilter) => _globalFilter = globalFilter;

  void setGrouping(List<String> grouping) {
    if (!_sameItems(_grouping, grouping)) _grouping = grouping;
  }

  /// The expanded state is replaced without a comparison, as upstream.
  void setExpanded(Expanded expanded) => _expanded = expanded;

  void setPagination(Pagination pagination) {
    if (_pagination != pagination) _pagination = pagination;
  }
}

/// Whether two slices have equal items. Records and filter values compare by their fields.
bool _sameItems(List<Object> a, List<Object> b) {
  if (identical(a, b)) return true;
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}
