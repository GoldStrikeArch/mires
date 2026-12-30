// The random tiles of program.mjs and their geometry.
import 'dart:math';

import 'constraints.dart';
import 'dashboard.dart';
import 'main.dart';
import 'model.dart';
import 'random.dart';

const _titles = ['Revenue', 'Größe', '売上', 'Traffic 📈', 'Обзор', 'Errors & <alerts>', 'Latency', 'Café'];

/// About as many rows as a full grid of these tiles has.
int rowsFor(int count, int cols) => 1 + count * 5 ~/ cols;

final class Generator {
  final Input _input;
  final Mulberry32 _random;

  Generator(this._input) : _random = Mulberry32(_input.seed + _input.salt);

  int _pick(int n) => _random.below(n);
  String value() => 'Value ${_pick(1000)}';

  TileData tile(int n) => TileData(
        id: '${_input.prefix}$n',
        title: '${_titles[_pick(_titles.length)]} $n',
        text: value(),
        color: 'rgb(${_pick(256)}, ${_pick(256)}, ${_pick(256)})',
      );

  LayoutItem item(String i, int cols, int rows) {
    final w = min(cols, 1 + _pick(4));
    final x = _pick(cols - w + 1);
    final y = _pick(rows);
    final h = 1 + _pick(3);
    var item = LayoutItem(i, x.toDouble(), y.toDouble(), w.toDouble(), h.toDouble(),
        isStatic: _pick(100) < _input.statics);
    if (_pick(100) < _input.variety) item = _varied(item);
    if (_input.wild) item = _distorted(item, cols);
    if (_input.fractions) {
      item
        ..x += _pick(4) / 4
        ..y += _pick(4) / 4
        ..h += _pick(4) / 4;
    }
    return item;
  }

  LayoutItem _varied(LayoutItem item) => switch (_pick(8)) {
        0 => item.copyWith(limits: (minW: 2, maxW: 5, minH: null, maxH: null)),
        1 => item.copyWith(limits: (minW: null, maxW: null, minH: 2, maxH: 4)),
        2 => item.copyWith(isDraggable: false),
        3 => item.copyWith(isResizable: false),
        4 => item.copyWith(resizeHandles: [Handle.e, Handle.sw]),
        5 => item.copyWith(constraints: [SnapToGrid(2, 1)]),
        6 => item.copyWith(isBounded: false),
        _ => item.copyWith(isStatic: true, isDraggable: true),
      };

  LayoutItem _distorted(LayoutItem item, int cols) {
    final (:minW, :maxW, :minH, maxH: _) = item.limits;
    return switch (_pick(8)) {
      0 => item.copyWith(x: -3),
      1 => item.copyWith(w: cols + 4.0),
      2 => item.copyWith(y: double.infinity),
      3 => item.copyWith(h: 0),
      4 => item.copyWith(x: double.nan, w: double.negativeInfinity),
      5 => item.copyWith(limits: (minW: 6, maxW: 3, minH: minH, maxH: item.limits.maxH)),
      6 => item.copyWith(y: -2, limits: (minW: minW, maxW: maxW, minH: minH, maxH: 0)),
      _ => item,
    };
  }

  Layout layout(Tiles tiles, int cols) =>
      [for (final tile in tiles) item(tile.id, cols, rowsFor(tiles.length, cols))];
}
