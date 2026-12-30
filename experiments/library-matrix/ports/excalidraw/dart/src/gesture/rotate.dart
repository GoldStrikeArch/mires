// The rotation in element/resizeElements.ts.

import 'dart:math';

import '../element/element.dart';
import '../element/element_bounds.dart';
import '../element/update.dart';
import '../geometry/point.dart';
import '../scene/scene.dart';
import 'gesture.dart';

const _discreteStep = pi / 12;

double _angleTo(Point pointer, Point center, Modifiers modifiers) {
  final angle = 5 * pi / 2 + atan2(pointer.y - center.y, pointer.x - center.x);
  if (!modifiers.discreteAngle) return angle;
  final shifted = angle + _discreteStep / 2;
  return shifted - shifted.remainder(_discreteStep);
}

void rotate(
  Scene scene,
  List<Element> elements,
  ElementMap originals,
  Point pointer,
  Point center,
  Modifiers modifiers,
) {
  if (elements case [final element]) {
    final angle = _angleTo(pointer, coordsOf(element).middle, modifiers);
    return scene.mutate(element, Update(angle: normalizeAngle(angle)));
  }
  final centerAngle = _angleTo(pointer, center, modifiers);
  for (final element in elements) {
    final from = coordsOf(element).middle;
    final originalAngle = originals[element.id]?.angle ?? element.angle;
    final to = from.rotate(center, centerAngle + originalAngle - element.angle);
    scene.mutate(
      element,
      Update(
        x: element.x + (to.x - from.x),
        y: element.y + (to.y - from.y),
        angle: normalizeAngle(centerAngle + originalAngle),
      ),
    );
  }
  scene.triggerUpdate();
}
