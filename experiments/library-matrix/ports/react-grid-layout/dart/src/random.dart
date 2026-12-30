// The generator and the hash of program.mjs.
import 'dart:js_interop';

import 'model.dart';

@JS('Math.imul')
external int _imul(int a, int b);

/// mulberry32: a seeded generator of [0, 1). Web bitwise operators give unsigned 32-bit results.
final class Mulberry32 {
  int _state;
  Mulberry32(this._state);

  double next() {
    final s = _state = (_state + 0x6d2b79f5) & 0xffffffff;
    var t = _imul(s ^ (s >>> 15), 1 | s);
    t = (t + _imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return (t ^ (t >>> 14)) / 4294967296;
  }

  /// A whole number below [n].
  int below(int n) => (next() * n).floor();
}

/// A running hash of numbers, strings and layouts.
final class Hash {
  int value = 0;

  void add(int next) => value = (_imul(value, 31) + next).toSigned(32);

  void addText(String text) {
    for (var n = 0; n < text.length; n++) {
      add(text.codeUnitAt(n));
    }
  }

  /// Grid units are whole numbers or quarters; what is not finite counts as 0.
  void _addUnits(double units) => add(units.isFinite ? (units * 4).toInt() : 0);

  void _addCell(double x, double y, double w, double h) {
    _addUnits(x);
    _addUnits(y);
    _addUnits(w);
    _addUnits(h);
  }

  void addItem(LayoutItem? item) => item == null ? add(-1) : _addCell(item.x, item.y, item.w, item.h);
  void addPlaceholder(Placeholder? at) => at == null ? add(-1) : _addCell(at.x, at.y, at.w, at.h);

  void addLayout(Layout layout) {
    for (final item in layout) {
      addText(item.i);
      addItem(item);
      add((item.isStatic ? 2 : 0) + (item.moved ? 1 : 0));
    }
  }
}
