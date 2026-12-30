// element/dragElements.ts, without snapping.

import '../element/element.dart';
import '../element/element_bounds.dart';
import '../element/update.dart';
import '../geometry/platform.dart';
import '../geometry/point.dart';
import '../scene/scene.dart';
import 'gesture.dart';

/// Moves the elements by an offset from where the gesture found them.
void drag(
  Scene scene,
  List<Element> elements,
  ElementMap originals,
  Point offset,
  double? gridSize,
) {
  double toGrid(double value) =>
      gridSize == null ? value : roundHalfUp(value / gridSize) * gridSize;
  final targets = withOriginals(elements, originals);
  final bounds = commonBounds([for (final target in targets) target.original]);
  final dx = toGrid(bounds.minX + offset.x) - bounds.minX;
  final dy = toGrid(bounds.minY + offset.y) - bounds.minY;
  for (final (:latest, :original) in targets) {
    scene.mutate(latest, Update(x: original.x + dx, y: original.y + dy));
  }
}
