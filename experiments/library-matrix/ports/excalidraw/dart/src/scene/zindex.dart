// element/zindex.ts: moves the selected elements through the z-order.

import 'dart:math';

import '../element/element.dart';
import 'order.dart';
import 'selection.dart';

/// [left] is towards the back.
enum Direction { left, right }

/// Neighboring positions, both ends included.
typedef _Run = ({int first, int last});

List<Element> moveByOne(
  List<Element> all,
  Set<String> ids,
  Direction direction,
) {
  final positions = _positionsToMove(all, selectedElements(all, ids));
  final targets = toMap(positions.map((position) => all[position]));
  final runs = _contiguousRuns(positions);
  final ordered = direction == .right ? runs.reversed : runs;
  final moved = ordered.fold(
    all,
    (elements, run) => _moveRun(elements, run, direction),
  );
  syncMovedIndices(moved, targets);
  return moved;
}

List<Element> moveToEnd(
  List<Element> elements,
  Set<String> ids,
  Direction direction,
) {
  final selected = toMap(selectedElements(elements, ids));
  final positions = _positionsToMove(elements, [
    for (final element in elements)
      if (selected.containsKey(element.id)) element,
  ]);
  final targets = toMap(positions.map((position) => elements[position]));
  final (start, end) = switch (direction) {
    .left => (0, (positions.lastOrNull ?? -1) + 1),
    .right => (positions.firstOrNull ?? 0, elements.length),
  };
  final displaced = [
    for (var i = start; i < end; i++)
      if (!positions.contains(i)) elements[i],
  ];
  final moved = [
    ...elements.take(start),
    if (direction == .left) ...targets.values,
    ...displaced,
    if (direction == .right) ...targets.values,
    ...elements.skip(end),
  ];
  syncMovedIndices(moved, targets);
  return moved;
}

List<Element> _moveRun(List<Element> elements, _Run run, Direction direction) {
  final (:first, :last) = run;
  final boundary = direction == .left ? first : last;
  final target = _targetPosition(elements, boundary, direction);
  if (target == null || target == boundary) return elements;
  final moving = elements.sublist(first, last + 1);
  return switch (direction) {
    .left => [
      ...elements.take(target),
      ...moving,
      ...elements.getRange(target, first),
      ...elements.skip(last + 1),
    ],
    .right => [
      ...elements.take(first),
      ...elements.getRange(last + 1, target + 1),
      ...moving,
      ...elements.skip(target + 1),
    ],
  };
}

/// The positions of the elements to move, and of deleted elements between two
/// of them.
List<int> _positionsToMove(List<Element> elements, List<Element> toMove) {
  final ids = toMap(toMove);
  final positions = <int>[];
  final deleted = <int>[];
  var deletedFrom = -1;
  for (final (position, element) in elements.indexed) {
    if (ids.containsKey(element.id)) {
      positions
        ..addAll(deleted)
        ..add(position);
      deleted.clear();
      deletedFrom = position + 1;
    } else if (element.isDeleted && deletedFrom == position) {
      deleted.add(position);
      deletedFrom = position + 1;
    } else {
      deleted.clear();
    }
  }
  return positions;
}

List<_Run> _contiguousRuns(List<int> positions) {
  final runs = <_Run>[];
  for (final position in positions) {
    if (runs.lastOrNull case (:final first, :final last)
        when last == position - 1) {
      runs.last = (first: first, last: position);
    } else {
      runs.add((first: position, last: position));
    }
  }
  return runs;
}

/// The position that a run moves to: past the next visible element, or past its
/// whole group.
int? _targetPosition(
  List<Element> elements,
  int boundary,
  Direction direction,
) {
  final candidate = switch (direction) {
    .left => elements.lastIndexWhere(
      (element) => !element.isDeleted,
      max(0, boundary - 1),
    ),
    .right => elements.indexWhere(
      (element) => !element.isDeleted,
      boundary + 1,
    ),
  };
  if (candidate == -1) return null;
  final groupId = elements[candidate].groupIds.lastOrNull;
  if (groupId == null) return candidate;
  final siblings = elementsInGroup(elements, groupId);
  return elements.indexOf(direction == .left ? siblings.first : siblings.last);
}
