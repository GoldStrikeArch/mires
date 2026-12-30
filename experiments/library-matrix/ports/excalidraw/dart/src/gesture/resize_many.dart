// The other half of element/resizeElements.ts: resizes a whole selection.

import 'dart:math';

import '../element/element.dart';
import '../element/element_bounds.dart';
import '../element/update.dart';
import '../geometry/bounds.dart';
import '../geometry/point.dart';
import '../scene/scene.dart';
import 'gesture.dart';
import 'resize.dart';

void resize(
  Scene scene,
  List<Element> elements,
  ElementMap originals,
  Handle handle,
  Point pointer,
  Modifiers modifiers,
) {
  final targets = withOriginals(elements, originals);
  if (elements.length != 1) {
    _resizeMany(scene, targets, handle, pointer, modifiers);
  } else if (targets case [final target]) {
    resizeOne(scene, target, handle, pointer, modifiers);
  }
}

void _resizeMany(
  Scene scene,
  List<Target> targets,
  Handle handle,
  Point pointer,
  Modifiers modifiers,
) {
  final bounds = commonBounds([for (final target in targets) target.original]);
  final anchor = _fixedPoint(bounds, handle, modifiers);
  final (pointerWidth, nextHeight) = _sizeAtPointer(
    bounds,
    handle,
    pointer,
    anchor,
    modifiers,
  );
  if (pointerWidth == 0 || nextHeight == 0) return;
  final ratio = bounds.width / bounds.height;
  final nextWidth =
      modifiers.keepRatio && (pointerWidth / nextHeight - ratio).abs() > 0.001
      ? nextHeight * ratio
      : pointerWidth;
  final (scaleX, scaleY) = _scales(
    targets,
    handle,
    modifiers,
    nextWidth.abs() / bounds.width,
    nextHeight.abs() / bounds.height,
  );
  final flipX =
      (handle.movesEast && pointer.x < anchor.x) ||
      (handle.movesWest && pointer.x > anchor.x);
  final flipY =
      (handle.movesSouth && pointer.y < anchor.y) ||
      (handle.movesNorth && pointer.y > anchor.y);
  final factorX = flipX ? -1.0 : 1.0;
  final factorY = flipY ? -1.0 : 1.0;

  Update updateOf(Element original) {
    final width = original.width * scaleX;
    final height = original.height * scaleY;
    // A box has its position at the other corner once it is mirrored.
    final shiftX = flipX && !original.hasPoints ? width : 0.0;
    final shiftY = flipY && !original.hasPoints ? height : 0.0;
    return Update(
      x: anchor.x + factorX * ((original.x - anchor.x) * scaleX + shiftX),
      y: anchor.y + factorY * ((original.y - anchor.y) * scaleY + shiftY),
      width: width,
      height: height,
      angle: normalizeAngle(original.angle * factorX * factorY),
      points: original.hasPoints
          ? rescaledPoints(
              original,
              width * factorX,
              height * factorY,
              normalize: false,
            )
          : null,
    );
  }

  final updates = [
    for (final (:latest, :original) in targets) (latest, updateOf(original)),
  ];
  for (final (latest, update) in updates) {
    scene.mutate(latest, update);
  }
  scene.triggerUpdate();
}

/// The point on the other side of the selection, which does not move.
Point _fixedPoint(Bounds bounds, Handle handle, Modifiers modifiers) {
  if (modifiers.fromCenter) return bounds.middle;
  final center = bounds.center;
  return Point(
    handle.movesEast
        ? bounds.minX
        : handle.movesWest
        ? bounds.maxX
        : center.x,
    handle.movesSouth
        ? bounds.minY
        : handle.movesNorth
        ? bounds.maxY
        : center.y,
  );
}

/// The width and the height of the whole selection under the pointer.
(double, double) _sizeAtPointer(
  Bounds bounds,
  Handle handle,
  Point pointer,
  Point anchor,
  Modifiers modifiers,
) {
  final factor = modifiers.fromCenter ? 2.0 : 1.0;
  final reach = pointer - anchor;
  if (modifiers.keepRatio) {
    final scale =
        max(reach.x.abs() / bounds.width, reach.y.abs() / bounds.height) *
        factor;
    return (
      bounds.width * scale * reach.x.sign,
      bounds.height * scale * reach.y.sign,
    );
  }
  return (
    handle.isHorizontal ? reach.x.abs() * factor : bounds.width,
    handle.isVertical ? reach.y.abs() * factor : bounds.height,
  );
}

/// The factors for both sides. Rotated and grouped elements keep their ratio.
(double, double) _scales(
  List<Target> targets,
  Handle handle,
  Modifiers modifiers,
  double ratioX,
  double ratioY,
) {
  final keepsRatio =
      modifiers.keepRatio ||
      targets.any(
        (target) =>
            target.latest.angle != 0 || target.latest.groupIds.isNotEmpty,
      );
  if (!keepsRatio) {
    return (handle.isHorizontal ? ratioX : 1, handle.isVertical ? ratioY : 1);
  }
  final scale = handle.isCorner
      ? max(ratioX, ratioY)
      : handle.isHorizontal
      ? ratioX
      : ratioY;
  return (scale, scale);
}
