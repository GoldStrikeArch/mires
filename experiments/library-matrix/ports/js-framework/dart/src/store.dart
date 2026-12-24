// The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
// `react-hooks` entry (libraries/js-framework/reference.mjs).

typedef Random = double Function();

/// `Math.imul` on unsigned 32-bit operands. dart2js ints are doubles, so the product is split.
int _imul(int a, int b) {
  final high = ((a >>> 16) * b) & 0xffff;
  return ((high << 16) + (a & 0xffff) * b) & 0xffffffff;
}

Random mulberry32(int seed) {
  var state = seed & 0xffffffff;
  return () {
    state = (state + 0x6d2b79f5) & 0xffffffff;
    final s = state;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = ((t + _imul(t ^ (t >>> 7), 61 | t)) & 0xffffffff) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  };
}

Random _next = mulberry32(0);
int _nextId = 1;
int _rows = 1000;

void reset({required int seed, required int firstId, required int rows}) {
  _next = mulberry32(seed);
  _nextId = firstId;
  _rows = rows;
}

int _random(int max) => (_next() * 1000).round() % max;

const _adjectives = [
  'pretty', 'large', 'big', 'small', 'tall', 'short', 'long', 'handsome', 'plain', 'quaint', 'clean', 'elegant',
  'easy', 'angry', 'crazy', 'helpful', 'mushy', 'odd', 'unsightly', 'adorable', 'important', 'inexpensive', 'cheap',
  'expensive', 'fancy',
];
const _colours = [
  'red', 'yellow', 'blue', 'green', 'pink', 'brown', 'purple', 'brown', 'white', 'black', 'orange',
];
const _nouns = [
  'table', 'chair', 'house', 'bbq', 'desk', 'car', 'pony', 'cookie', 'sandwich', 'burger', 'pizza', 'mouse',
  'keyboard',
];

final class RowData {
  final int id;
  final String label;
  const RowData(this.id, this.label);
}

final class TableState {
  final List<RowData> data;
  final int selected;
  const TableState(this.data, this.selected);
}

sealed class TableAction {
  const TableAction();
}

final class Run extends TableAction {
  const Run();
}

final class RunLots extends TableAction {
  const RunLots();
}

final class Add extends TableAction {
  const Add();
}

final class Update extends TableAction {
  const Update();
}

final class Clear extends TableAction {
  const Clear();
}

final class SwapRows extends TableAction {
  const SwapRows();
}

final class Remove extends TableAction {
  final int id;
  const Remove(this.id);
}

final class Select extends TableAction {
  final int id;
  const Select(this.id);
}

String _pick(List<String> words) => words[_random(words.length)];

List<RowData> _buildData(int count) => List.generate(
    count, (_) => RowData(_nextId++, '${_pick(_adjectives)} ${_pick(_colours)} ${_pick(_nouns)}'),
    growable: false);

const initialState = TableState([], 0);

TableState reducer(TableState state, TableAction action) {
  final TableState(:data, :selected) = state;
  switch (action) {
    case Run():
      return TableState(_buildData(_rows), 0);
    case RunLots():
      return TableState(_buildData(_rows * 10), 0);
    case Add():
      return TableState(data + _buildData(_rows), selected);
    case Update():
      final newData = data.toList(growable: false);
      for (var i = 0; i < newData.length; i += 10) {
        final r = newData[i];
        newData[i] = RowData(r.id, '${r.label} !!!');
      }
      return TableState(newData, selected);
    case Clear():
      return TableState([], 0);
    case SwapRows():
      final newData = data.toList(growable: false);
      if (data.length > _rows - 2) {
        final d1 = newData[1], d998 = newData[_rows - 2];
        newData[1] = d998;
        newData[_rows - 2] = d1;
      }
      return TableState(newData, selected);
    case Remove(:final id):
      final index = data.indexWhere((d) => d.id == id);
      return TableState(data.sublist(0, index) + data.sublist(index + 1), selected);
    case Select(:final id):
      return TableState(data, id);
  }
}
