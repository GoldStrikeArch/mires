// The seeded program of libraries/tanstack-table/reference.mjs.

import 'dart:js_interop';
import 'dart:math' as math;

import 'cell.dart';
import 'filter_fns.dart';
import 'row.dart';
import 'row_models.dart';
import 'table.dart';

typedef Program = ({
  int seed,
  int salt,
  int rows,
  int pageSize,
  int repeat,
  List<String> script,
  bool detail,
});

/// The only 32-bit wrapping multiplication: `*` on web ints is a double multiplication.
@JS('Math.imul')
external int _imul(int a, int b);

/// `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional.
int _mixNumber(int hash, double value) => (_imul(hash, 31) + value).truncate().toSigned(32);

int _mixString(int hash, String text) {
  for (var i = 0; i < text.length; i++) {
    hash = (_imul(hash, 31) + text.codeUnitAt(i)).toSigned(32);
  }
  return hash;
}

/// mulberry32: a seeded generator of [0, 1). Web bitwise operators give unsigned 32-bit results.
final class _Random {
  int _state;

  _Random(this._state);

  double next() {
    final s = _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }

  /// A random integer below [n].
  int below(int n) => (next() * n).floor();

  T pick<T>(List<T> items) => items[below(items.length)];
}

const _firstNames = [
  'Ada', 'Alan', 'Barbara', 'Claude', 'Dennis', 'Donald', 'Edsger', 'Frances', 'Grace', 'Guido', //
  'Hedy', 'Jean', 'John', 'Karen', 'Katherine', 'Ken', 'Leslie', 'Linus', 'Margaret', 'Niklaus',
  'Radia', 'Robin', 'Shafi', 'Tony',
];
const _lastNames = [
  'Allen', 'Backus', 'Dijkstra', 'Goldwasser', 'Hamilton', 'Hoare', 'Hopper', 'Johnson', //
  'Kernighan', 'Knuth', 'Lamarr', 'Lamport', 'Liskov', 'Lovelace', 'Milner', 'Perlman', 'Ritchie',
  'Shannon', 'Thompson', 'Torvalds', 'Turing', 'Wirth',
];
const _statuses = ['relationship', 'complicated', 'single'];
const _regions = ['north', 'south', 'east', 'west', 'central', 'coast', 'island'];
const _searches = ['an', 'er', 'th', 'on', 'li', 'gr', 'zz', 'a1', '7'];

/// One value per column, in the order of [_columns].
List<Cell> _makePerson(_Random random) => [
      random.pick(_firstNames),
      random.pick(_lastNames),
      '${'abcdefgh'[random.below(8)]}${random.below(400)}-${random.below(30)}',
      random.below(40) == 0 ? null : (18 + random.below(60)).toDouble(),
      random.below(1000).toDouble(),
      random.below(10000) / 100,
      random.pick(_statuses),
      random.pick(_regions),
    ];

const _columns = [
  Column(0, 'firstName',
      sortFn: SortFn.text,
      filterFn: FilterFn.includesString,
      aggregationFn: AggregationFn.uniqueCount,
      enableGlobalFilter: true),
  Column(1, 'lastName',
      sortFn: SortFn.text,
      filterFn: FilterFn.includesString,
      aggregationFn: AggregationFn.count,
      enableGlobalFilter: true),
  Column(2, 'code',
      sortFn: SortFn.alphanumeric,
      filterFn: FilterFn.startsWith,
      aggregationFn: AggregationFn.first,
      enableGlobalFilter: true),
  Column(3, 'age',
      sortFn: SortFn.basic,
      filterFn: FilterFn.inNumberRange,
      aggregationFn: AggregationFn.mean,
      enableGlobalFilter: false),
  Column(4, 'visits',
      sortFn: SortFn.basic,
      filterFn: FilterFn.inNumberRange,
      aggregationFn: AggregationFn.sum,
      enableGlobalFilter: false),
  Column(5, 'progress',
      sortFn: SortFn.basic,
      filterFn: FilterFn.inNumberRange,
      aggregationFn: AggregationFn.median,
      enableGlobalFilter: false),
  Column(6, 'status',
      sortFn: SortFn.text,
      filterFn: FilterFn.equalsString,
      aggregationFn: AggregationFn.count,
      enableGlobalFilter: true),
  Column(7, 'region',
      sortFn: SortFn.text,
      filterFn: FilterFn.equalsString,
      aggregationFn: AggregationFn.max,
      enableGlobalFilter: true),
];
const _groupings = [
  ['status'],
  ['region'],
  ['region', 'status'],
  ['status', 'region', 'firstName'],
];

FilterValue _filterValue(_Random random, String id) {
  switch (id) {
    case 'firstName':
      return Search(random.pick(_firstNames).substring(0, 2));
    case 'lastName':
      return Search(random.pick(_lastNames).substring(1, 3));
    case 'code':
      return Search('${'ABCDEFGH'[random.below(8)]}${1 + random.below(9)}');
    case 'age':
      final low = 18 + random.below(40);
      return Range(low.toDouble(), (low + 5 + random.below(30)).toDouble());
    case 'visits':
      final low = random.below(700);
      return Range((low + 300).toDouble(), low.toDouble());
    case 'progress':
      final low = random.below(60);
      return Range(low + 0.5, low + 40.25);
    case 'status':
      return Search(random.pick(_statuses));
    default:
      return Search(random.pick(_regions));
  }
}

void _act(Table table, _Random random, int pageSize, String op) {
  // Every change but paging returns to the first page, as a grid does.
  if (op != 'page') table.setPagination((pageIndex: 0, pageSize: pageSize));
  switch (op) {
    case 'sort':
      table.setSorting([(id: random.pick(_columns).id, desc: random.below(2) == 1)]);
    case 'multisort':
      final first = random.below(8);
      table.setSorting([
        (id: _columns[first].id, desc: random.below(2) == 1),
        (id: _columns[(first + 1 + random.below(7)) % 8].id, desc: random.below(2) == 1),
      ]);
    case 'unsort':
      table.setSorting([]);
    case 'filter':
      final id = random.pick(_columns).id;
      final value = _filterValue(random, id);
      table.setColumnFilters((_) => [(id: id, value: value)]);
    case 'narrow':
      final id = random.pick(_columns).id;
      final value = _filterValue(random, id);
      table.setColumnFilters((old) => [
            for (final filter in old)
              if (filter.id != id) filter,
            (id: id, value: value),
          ]);
    case 'unfilter':
      table.setColumnFilters((_) => []);
    case 'search':
      table.setGlobalFilter(random.pick(_searches));
    case 'unsearch':
      table.setGlobalFilter(null);
    case 'group':
      table.setGrouping(random.pick(_groupings));
    case 'ungroup':
      table.setGrouping([]);
    case 'expand':
      table.setExpanded(const Expanded.all());
    case 'open':
      table.setExpanded(Expanded.rows({
        for (final row in table.getSortedRowModel().rows.take(5)) row.id: true,
      }));
    case 'collapse':
      table.setExpanded(Expanded.rows({}));
    case 'page':
      final pages = (table.getPrePaginatedRowModel().rows.length / pageSize).ceil();
      table.setPagination((pageIndex: random.below(math.max(pages, 1)), pageSize: pageSize));
  }
}

/// The steps of the program: lists of strings, numbers, nulls and lists.
List<Object> runProgram(Program input) {
  final Program(:seed, :pageSize, :detail) = input;
  final people = _Random(seed + input.salt);
  final data = [for (var i = 0; i < input.rows; i++) _makePerson(people)];
  final random = _Random(seed);
  final table = Table(data, _columns, (pageIndex: 0, pageSize: pageSize));
  final out = <Object>[];
  var hash = 0;

  // Reads every cell of the visible page, and reports on the step.
  void render(String op) {
    final model = table.getRowModel();
    final cells = <Object>[];
    for (final row in model.rows) {
      hash = _mixNumber(_mixString(hash, row.id), row.depth.toDouble());
      final line = <Object?>[row.id, row.depth, row.subRows.length];
      for (final column in _columns) {
        final value = row.getValue(column);
        if (value is String) {
          hash = _mixString(hash, value);
        } else if (value is double) {
          hash = _mixNumber(hash, value);
        }
        if (detail) line.add(value);
      }
      if (detail) cells.add(line);
    }
    out.add([
      op,
      table.getFilteredRowModel().flatRows.length,
      table.getGroupedRowModel().rows.length,
      table.getPrePaginatedRowModel().rows.length,
      model.rows.length,
      model.flatRows.length,
      hash,
      if (detail) cells,
    ]);
  }

  render('mount');
  for (var repeat = 0; repeat < input.repeat; repeat++) {
    for (final op in input.script) {
      _act(table, random, pageSize, op);
      render(op);
    }
  }
  return out;
}
