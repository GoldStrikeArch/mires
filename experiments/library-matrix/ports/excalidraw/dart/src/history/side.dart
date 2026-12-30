// One side of a delta: some properties of an element. The package loops over the
// keys of an object.

import '../element/element.dart';
import '../element/update.dart';

/// All properties of an element.
Update everythingOf(Element element, {bool? isDeleted}) => Update(
  x: element.x,
  y: element.y,
  width: element.width,
  height: element.height,
  angle: element.angle,
  points: element.points,
  backgroundColor: element.backgroundColor,
  strokeWidth: element.strokeWidth,
  roundness: element.roundness,
  groupIds: element.groupIds,
  index: element.index,
  isDeleted: isDeleted ?? element.isDeleted,
  version: element.version,
  versionNonce: element.versionNonce,
);

/// The properties of [element] that are different in [other].
Update differences(Element element, Element other) {
  T? changed<T>(T? value, T? otherValue) => value == otherValue ? null : value;
  List<T>? changedList<T>(List<T> values, List<T> others) =>
      _equalLists(values, others) ? null : values;
  return Update(
    x: changed(element.x, other.x),
    y: changed(element.y, other.y),
    width: changed(element.width, other.width),
    height: changed(element.height, other.height),
    angle: changed(element.angle, other.angle),
    points: changedList(element.points, other.points),
    backgroundColor: changed(element.backgroundColor, other.backgroundColor),
    strokeWidth: changed(element.strokeWidth, other.strokeWidth),
    roundness: changed(element.roundness, other.roundness),
    groupIds: changedList(element.groupIds, other.groupIds),
    index: changed(element.index, other.index),
    isDeleted: changed(element.isDeleted, other.isDeleted),
    version: changed(element.version, other.version),
    versionNonce: changed(element.versionNonce, other.versionNonce),
  );
}

/// The same properties as [side] has, with the values of [element].
Update refresh(Update side, Element element) => Update(
  x: side.x == null ? null : element.x,
  y: side.y == null ? null : element.y,
  width: side.width == null ? null : element.width,
  height: side.height == null ? null : element.height,
  angle: side.angle == null ? null : element.angle,
  points: side.points == null ? null : element.points,
  backgroundColor: side.backgroundColor == null
      ? null
      : element.backgroundColor,
  strokeWidth: side.strokeWidth == null ? null : element.strokeWidth,
  roundness: side.roundness == null ? null : element.roundness,
  groupIds: side.groupIds == null ? null : element.groupIds,
  index: side.index == null ? null : element.index,
  isDeleted: side.isDeleted == null ? null : element.isDeleted,
  version: side.version == null ? null : element.version,
  versionNonce: side.versionNonce == null ? null : element.versionNonce,
);

/// The side without some of its properties.
Update without(Update side, {bool version = false, bool index = false}) =>
    Update(
      x: side.x,
      y: side.y,
      width: side.width,
      height: side.height,
      angle: side.angle,
      points: side.points,
      backgroundColor: side.backgroundColor,
      strokeWidth: side.strokeWidth,
      roundness: side.roundness,
      groupIds: side.groupIds,
      index: index ? null : side.index,
      isDeleted: side.isDeleted,
      version: version ? null : side.version,
      versionNonce: version ? null : side.versionNonce,
    );

/// Does any property that both sides have differ?
bool isInnerDifferent(Update a, Update b) =>
    _differs(a.x, b.x) ||
    _differs(a.y, b.y) ||
    _differs(a.width, b.width) ||
    _differs(a.height, b.height) ||
    _differs(a.angle, b.angle) ||
    _listsDiffer(a.points, b.points) ||
    _differs(a.backgroundColor, b.backgroundColor) ||
    _differs(a.strokeWidth, b.strokeWidth) ||
    _differs(a.roundness, b.roundness) ||
    _listsDiffer(a.groupIds, b.groupIds) ||
    _differs(a.index, b.index) ||
    _differs(a.isDeleted, b.isDeleted) ||
    _differs(a.version, b.version) ||
    _differs(a.versionNonce, b.versionNonce);

bool _differs<T extends Object>(T? a, T? b) => a != null && b != null && a != b;

bool _listsDiffer<T>(List<T>? a, List<T>? b) =>
    a != null && b != null && !_equalLists(a, b);

bool _equalLists<T>(List<T> a, List<T> b) {
  if (a.length != b.length) return false;
  for (var i = 0; i < a.length; i++) {
    if (a[i] != b[i]) return false;
  }
  return true;
}
