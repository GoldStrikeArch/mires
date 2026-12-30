// react/utils: comparing layouts and keeping one in step with the grid's children.
import 'dart:js_interop';

import 'collision.dart';
import 'constraints.dart';
import 'dom.dart';
import 'model.dart';
import 'react.dart';

bool _pairwise<T>(List<T> a, List<T> b, bool Function(T a, T b) isSame) {
  if (identical(a, b)) return true;
  if (a.length != b.length) return false;
  for (var n = 0; n < a.length; n++) {
    if (!isSame(a[n], b[n])) return false;
  }
  return true;
}

bool _sameNumber(double a, double b) => a == b || (a.isNaN && b.isNaN);

bool _sameHandles(List<Handle>? a, List<Handle>? b) =>
    a == null || b == null ? a == b : _pairwise(a, b, (a, b) => a == b);

bool _sameItem(LayoutItem a, LayoutItem b, {required bool ignoreMoved}) =>
    identical(a, b) ||
    a.i == b.i &&
        _sameNumber(a.x, b.x) &&
        _sameNumber(a.y, b.y) &&
        _sameNumber(a.w, b.w) &&
        _sameNumber(a.h, b.h) &&
        a.limits == b.limits &&
        (ignoreMoved || a.moved == b.moved) &&
        a.isStatic == b.isStatic &&
        a.isDraggable == b.isDraggable &&
        a.isResizable == b.isResizable &&
        a.isBounded == b.isBounded &&
        identical(a.constraints, b.constraints) &&
        _sameHandles(a.resizeHandles, b.resizeHandles);

bool isEqualLayout(Layout a, Layout b) => _pairwise(a, b, (a, b) => _sameItem(a, b, ignoreMoved: false));
bool isSameLayout(Layout a, Layout b) => _pairwise(a, b, (a, b) => _sameItem(a, b, ignoreMoved: true));
bool isSamePositions(Layout a, Layout b) => _pairwise(
    a,
    b,
    (a, b) =>
        a.i == b.i &&
        a.x == b.x &&
        a.y == b.y &&
        a.w == b.w &&
        a.h == b.h &&
        a.moved == b.moved &&
        a.isStatic == b.isStatic);

bool isSameChildren(JSAny? a, JSAny? b) =>
    _pairwise(childList(a), childList(b), (a, b) => (a as Element).key == (b as Element).key);

Map<String, LayoutItem> indexById(Layout layout) {
  final map = <String, LayoutItem>{};
  for (final item in layout) {
    map.putIfAbsent(item.i, () => item);
  }
  return map;
}

void _forEachChild(JSAny? children, void Function(String key, ChildProps props) visit) =>
    forEachElement(children, (element) {
      if (element.key case final key?) visit(key, element.props);
    });

/// The items of [initial] in the order of the children. A child without one is placed by its
/// `data-grid`, or below the others.
Layout synchronize(Layout initial, JSAny? children, double cols, double maxRows, Compactor compactor) {
  final existing = indexById(initial);
  final layout = <LayoutItem>[];
  _forEachChild(children, (i, props) {
    final item = existing[i];
    final grid = props.dataGrid;
    if (item != null) {
      layout.add(item.copyWith());
    } else if (grid != null) {
      final authored = LayoutItem(i, grid.x, grid.y, grid.w, grid.h, limits: grid.limits);
      layout.add(boundLayout([authored], cols, maxRows).single);
    } else {
      layout.add(LayoutItem(i, 0, bottom(layout), 1, 1));
    }
  });
  return compactor.compact(correctBounds(layout, cols), cols);
}

/// The current layout within new bounds, with the size limits its items were authored with.
Layout rebound(Layout state, Layout authored, JSAny? children, double cols, double maxRows) {
  final fromProps = indexById(authored);
  final fromChildren = <String, Limits>{};
  _forEachChild(children, (key, props) {
    if (props.dataGrid case final grid?) fromChildren[key] = grid.limits;
  });
  final unbounded = [
    for (final item in state)
      switch (fromProps[item.i]?.limits ?? fromChildren[item.i]) {
        null => item,
        final limits => item.copyWith(limits: limits),
      }
  ];
  return boundLayout(unbounded, cols, maxRows);
}
