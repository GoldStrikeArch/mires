/// The table's state: js-framework-benchmark's row data, seeded, with more kinds of reorder.
library;

import 'random.dart';

Random _random = Random(0);
int _nextId = 1;

void seed(int value, int firstId) {
  _random = Random(value);
  _nextId = firstId;
}

const _adjectives = [
  'pretty',
  'large',
  'big',
  'small',
  'tall',
  'short',
  'long',
  'handsome',
  'plain',
  'quaint',
  'clean',
  'elegant',
  'easy',
  'angry',
  'crazy',
  'helpful',
  'mushy',
  'odd',
  'unsightly',
  'adorable',
  'important',
  'inexpensive',
  'cheap',
  'expensive', 'fancy', 'naïve', //
];
const _colours = [
  'red', 'yellow', 'blue', 'green', 'pink', 'brown', 'purple', 'brown', 'white', 'black', 'orange', '紫色', //
];
const _nouns = [
  'table', 'chair', 'house', 'bbq', 'desk', 'car', 'pony', 'cookie', 'sandwich', 'burger', 'pizza', 'mouse',
  'keyboard', '🦊', //
];

String _pick(List<String> words) => words[_random.below(words.length)];
String _label() => '${_pick(_adjectives)} ${_pick(_colours)} ${_pick(_nouns)}';

/// Rows are compared by identity, so an edited row is a new one.
final class Row {
  Row(this.id, this.label);
  final int id;
  final String label;
}

Row _createRow() => Row(_nextId++, _label());
List<Row> _createRows(int count) => List.generate(count, (_) => _createRow());

List<T> _shuffled<T>(List<T> items) {
  final out = [...items];
  for (var i = out.length - 1; i > 0; i--) {
    final j = _random.below(i + 1);
    final item = out[i];
    out[i] = out[j];
    out[j] = item;
  }
  return out;
}

List<T> sample<T>(List<T> items, int least) {
  final shuffled = _shuffled(items);
  return shuffled.sublist(0, least + _random.below(items.length - least + 1));
}

final class Table {
  Table(this.rows, this.selected);
  final List<Row> rows;
  final int selected;
}

final emptyTable = Table(const [], 0);

enum Command { create, append, update, edit, shuffle, swap, insert, drop, reverse, clear }

sealed class Action {}

final class Run extends Action {
  Run(this.command, this.count);
  final Command command;
  final int count;
}

final class Select extends Action {
  Select(this.id);
  final int id;
}

final class Remove extends Action {
  Remove(this.id);
  final int id;
}

List<Row> _editTenth(List<Row> rows) {
  final out = [...rows];
  for (var edits = (rows.length / 10).ceil(); edits > 0; edits--) {
    final index = _random.below(rows.length);
    out[index] = Row(rows[index].id, _label());
  }
  return out;
}

List<Row> _swapped(List<Row> rows) {
  if (rows.length < 2) return rows;
  final i = _random.below(rows.length);
  final j = _random.below(rows.length);
  return [...rows]
    ..[i] = rows[j]
    ..[j] = rows[i];
}

List<Row> _inserted(List<Row> rows) => [
  for (final row in rows) ...[if (_random.below(10) == 0) _createRow(), row],
  _createRow(),
];

Table reduce(Table table, Action action) {
  final Table(:rows, :selected) = table;
  return switch (action) {
    Select(:final id) => Table(rows, id),
    Remove(:final id) => Table([...rows.where((row) => row.id != id)], selected),
    Run(:final command, :final count) => switch (command) {
      .create => Table(_createRows(count), 0),
      .append => Table([...rows, ..._createRows(count)], selected),
      .update => Table([
        for (final (i, row) in rows.indexed) i % 10 == 0 ? Row(row.id, '${row.label} !!!') : row,
      ], selected),
      .edit => Table(_editTenth(rows), selected),
      .shuffle => Table(_shuffled(rows), selected),
      .swap => Table(_swapped(rows), selected),
      .insert => Table(_inserted(rows), selected),
      .drop => Table([...rows.where((_) => _random.below(10) != 0)], selected),
      .reverse => Table([...rows.reversed], selected),
      .clear => Table(const [], 0),
    },
  };
}
