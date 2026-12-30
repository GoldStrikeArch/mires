import '../element/element.dart';
import '../element/element_bounds.dart';
import '../element/hit_test.dart';
import '../element/update.dart';
import '../geometry/point.dart';
import '../gesture/drag.dart' as gesture;
import '../gesture/gesture.dart';
import '../gesture/resize_many.dart' as gesture;
import '../gesture/rotate.dart' as gesture;
import '../scene/order.dart';
import '../scene/scene.dart';
import '../scene/selection.dart';
import '../scene/zindex.dart';
import 'generator.dart';
import 'input.dart';
import 'random.dart';

const _hitThreshold = 10.0;

/// The pointer and menu actions of the editor over one scene, as in editor.mjs
/// of the reference. Each returns the elements it hit or changed.
final class Editor {
  final Scene scene;
  final Mulberry32 _random;
  final Generator _generator;
  final Input _input;
  Selection _selection = const Selection();
  int _groups = 0;

  Editor(this.scene, this._random, this._generator, this._input);

  List<Element> get selected =>
      selectedElements(scene.visible, _selection.elementIds);

  void clearSelection() => _select({});

  List<Element> click() {
    final point = _pointNearElement();
    final hits = [
      for (final element in scene.visible)
        if (isHit(element, point, _hitThreshold)) element,
    ];
    final target = switch (hits) {
      // A hit in the margin of the top element gives way to the one below it.
      [..., final below, final top] =>
        isHit(top, point, _hitThreshold / 2) ? top : below,
      _ => hits.firstOrNull,
    };
    final extend = _random.isOneIn(3);
    if (target != null) {
      _select({if (extend) ..._selection.elementIds, target.id});
    } else if (!extend) {
      clearSelection();
    }
    return hits;
  }

  List<Element> marquee() {
    final box = Element(
      id: 'selection',
      kind: .selection,
      x: _random.next() * _input.spread,
      y: _random.next() * _input.spread,
      width: _random.next() * _input.marquee,
      height: _random.next() * _input.marquee,
    );
    _select(_idsOf(elementsInBox(scene.visible, box)));
    return selected;
  }

  List<Element> drag() {
    final elements = _grab();
    final originals = _originals();
    final gridSize = _random.isOneIn(4) ? 20.0 : null;
    var offset = Point.origin;
    for (var i = 0; i < _input.moves; i++) {
      offset += Point((_random.next() - 0.5) * 80, (_random.next() - 0.5) * 80);
      gesture.drag(scene, elements, originals, offset, gridSize);
    }
    return elements;
  }

  List<Element> resize() {
    final handle = _random.pick(Handle.values);
    return _transform(
      (elements, originals, pointer, _, modifiers) => gesture.resize(
        scene,
        elements,
        originals,
        handle,
        pointer,
        modifiers,
      ),
    );
  }

  List<Element> rotate() => _transform(
    (elements, originals, pointer, center, modifiers) =>
        gesture.rotate(scene, elements, originals, pointer, center, modifiers),
  );

  List<Element> group() {
    final elements = _grab();
    if (elements.length < 2 || _isOneGroup(elements)) return const [];
    final groupId = 'g${_groups++}';
    final chosen = _idsOf(elements);
    final grouped = [
      for (final element in scene.elements)
        chosen.contains(element.id)
            ? element.updated(Update(groupIds: [...element.groupIds, groupId]))
            : element,
    ];
    bool isMember(Element element) => element.groupIds.contains(groupId);
    // The group takes the place of its highest element.
    final members = elementsInGroup(grouped, groupId);
    final last = grouped.lastIndexWhere(isMember);
    final reordered = [
      for (final element in grouped.take(last))
        if (!isMember(element)) element,
      ...members,
      ...grouped.skip(last + 1),
    ];
    syncMovedIndices(reordered, toMap(members));
    scene.replaceAll(reordered);
    _selection = _selection.withGroup(groupId, scene.visible);
    return selected;
  }

  List<Element> ungroup() {
    if (_selection.selectedGroups.isEmpty) return const [];
    final elements = selected;
    Element ungrouped(Element element) {
      final groupIds = [
        for (final groupId in element.groupIds)
          if (!_selection.hasGroup(groupId)) groupId,
      ];
      return groupIds.length == element.groupIds.length
          ? element
          : element.updated(Update(groupIds: groupIds));
    }

    scene.replaceAll([
      for (final element in scene.elements) ungrouped(element),
    ]);
    _select(_selection.elementIds);
    return elements;
  }

  List<Element> reorder() {
    _grab();
    final ids = _selection.elementIds;
    // One step is the common case: it is the one that makes the indices longer.
    final next = switch (_random.below(6)) {
      0 || 2 => moveByOne(scene.elements, ids, .left),
      1 || 3 => moveByOne(scene.elements, ids, .right),
      4 => moveToEnd(scene.elements, ids, .left),
      _ => moveToEnd(scene.elements, ids, .right),
    };
    scene.replaceAll(next);
    return selected;
  }

  List<Element> create() {
    final element = _generator.element();
    // Mostly right below the selection, which makes the indices longer;
    // otherwise on top.
    if (selected.firstOrNull case final above? when !_random.isOneIn(8)) {
      scene.insertAt(element, scene.positionOf(above.id));
    } else {
      scene.insert(element);
    }
    _select({element.id});
    return [element];
  }

  List<Element> restyle() {
    _grab();
    switch (_random.below(3)) {
      case 0:
        final update = Update(backgroundColor: _random.pick(backgroundColors));
        _updateSelected((_) => update);
      case 1:
        final update = Update(strokeWidth: 1 + _random.below(4));
        _updateSelected((_) => update);
      case _:
        final isRound = _random.isOneIn(2);
        _updateSelected(
          (element) =>
              Update(roundness: isRound ? roundnessOf(element.kind) : .sharp),
        );
    }
    return selected;
  }

  List<Element> remove() {
    final elements = _grab();
    _updateSelected((_) => const Update(isDeleted: true));
    clearSelection();
    return elements;
  }

  Set<String> _idsOf(List<Element> elements) => {
    for (final element in elements) element.id,
  };

  void _select(Set<String> ids) =>
      _selection = Selection.ofElements(ids, scene.visible, _selection);

  /// The selection, or a click on some element when there is none.
  List<Element> _grab() {
    if (selected.isEmpty) _select({_random.pick(scene.visible).id});
    return selected;
  }

  /// What pointer down keeps for the length of a gesture.
  ElementMap _originals() =>
      toMap([for (final element in scene.visible) element.deepCopy()]);

  Point _pointNearElement() {
    final anywhere = Point(
      _random.next() * _input.spread,
      _random.next() * _input.spread,
    );
    if (_random.isOneIn(4)) return anywhere;
    final near = _random.pick(scene.visible);
    return Point(
      near.x + (_random.next() * 1.2 - 0.1) * near.width,
      near.y + (_random.next() * 1.2 - 0.1) * near.height,
    );
  }

  List<Element> _transform(
    void Function(List<Element>, ElementMap, Point, Point, Modifiers) apply,
  ) {
    final elements = _grab();
    final originals = _originals();
    final center = commonBounds(elements).middle;
    final modifiers = (
      discreteAngle: _random.isOneIn(4),
      fromCenter: _random.isOneIn(4),
      keepRatio: _random.isOneIn(3),
    );
    for (var i = 0; i < _input.moves; i++) {
      final offset = Point(
        (_random.next() - 0.5) * 600,
        (_random.next() - 0.5) * 600,
      );
      apply(elements, originals, center + offset, center, modifiers);
    }
    return elements;
  }

  bool _isOneGroup(List<Element> elements) {
    if (_selection.selectedGroups case [final groupId]) {
      final members = _idsOf(elementsInGroup(scene.elements, groupId));
      return elements.every((element) => members.contains(element.id));
    }
    return false;
  }

  /// Replaces the selected elements by changed ones.
  void _updateSelected(Update Function(Element) change) => scene.replaceAll([
    for (final element in scene.elements)
      _selection.elementIds.contains(element.id)
          ? element.updated(change(element))
          : element,
  ]);
}
