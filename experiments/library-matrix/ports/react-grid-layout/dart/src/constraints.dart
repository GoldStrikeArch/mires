// core/constraints and core/validation.
import 'dart:math';

import 'model.dart';
import 'positions.dart';

final class ConstraintContext {
  final Geometry geometry;
  final double Function() containerHeight;
  const ConstraintContext(this.geometry, this.containerHeight);
}

/// Limits where an item can be or how large it can become; by default it changes nothing.
abstract base class Constraint {
  const Constraint();
  Cell constrainPosition(LayoutItem item, Cell cell, ConstraintContext context) => cell;
  GridSize constrainSize(LayoutItem item, GridSize size, Handle handle, ConstraintContext context) => size;
}

/// Keeps items within the columns and a number of rows.
abstract base class _Bounds extends Constraint {
  const _Bounds();
  double rows(ConstraintContext context);

  @override
  Cell constrainPosition(LayoutItem item, Cell cell, ConstraintContext context) => (
        x: clampTo(cell.x, 0, max(0, context.geometry.cols - item.w)),
        y: clampTo(cell.y, 0, max(0, rows(context) - item.h)),
      );

  @override
  GridSize constrainSize(LayoutItem item, GridSize size, Handle handle, ConstraintContext context) {
    final maxW = handle.isWest ? item.x + item.w : context.geometry.cols - item.x;
    final maxH = handle.isNorth ? item.y + item.h : rows(context) - item.y;
    return (w: clampTo(size.w, 1, max(1, maxW)), h: clampTo(size.h, 1, max(1, maxH)));
  }
}

final class GridBounds extends _Bounds {
  const GridBounds();
  @override
  double rows(ConstraintContext context) => context.geometry.maxRows;
}

final class ContainerBounds extends _Bounds {
  const ContainerBounds();
  @override
  double rows(ConstraintContext context) {
    final Geometry(:margin, :rowHeight, :maxRows) = context.geometry;
    final height = context.containerHeight();
    return height > 0 ? ((height + margin.y) / (rowHeight + margin.y)).floorToDouble() : maxRows;
  }
}

final class MinMaxSize extends Constraint {
  const MinMaxSize();
  @override
  GridSize constrainSize(LayoutItem item, GridSize size, Handle handle, ConstraintContext context) {
    final (:minW, :maxW, :minH, :maxH) = item.limits;
    return (
      w: clampTo(size.w, minW ?? 1, maxW ?? double.infinity),
      h: clampTo(size.h, minH ?? 1, maxH ?? double.infinity),
    );
  }
}

final class AspectRatio extends Constraint {
  final double ratio;
  const AspectRatio(this.ratio);

  @override
  GridSize constrainSize(LayoutItem item, GridSize size, Handle handle, ConstraintContext context) {
    final Geometry(:cols, :containerWidth, :margin, :rowHeight) = context.geometry;
    final colWidth = columnWidth(cols, containerWidth, margin.x, 0);
    final pixelHeight = (colWidth * size.w + margin.x * max(0, size.w - 1)) / ratio;
    return (w: size.w, h: max(1, round((pixelHeight + margin.y) / (rowHeight + margin.y))));
  }
}

final class SnapToGrid extends Constraint {
  final double stepX, stepY;

  SnapToGrid(this.stepX, this.stepY) {
    if (stepX <= 0 || stepY <= 0) {
      throw FormatException('snapToGrid: step values must be positive (got stepX=$stepX, stepY=$stepY)');
    }
  }

  @override
  Cell constrainPosition(LayoutItem item, Cell cell, ConstraintContext context) =>
      (x: round(cell.x / stepX) * stepX, y: round(cell.y / stepY) * stepY);
}

const defaultConstraints = <Constraint>[GridBounds(), MinMaxSize()];

/// Applies the constraints of the grid, then those of the item.
extension Constraints on List<Constraint> {
  Cell applyPosition(LayoutItem item, Cell cell, ConstraintContext context) => followedBy(item.constraints ?? const [])
      .fold(cell, (cell, constraint) => constraint.constrainPosition(item, cell, context));

  GridSize applySize(LayoutItem item, GridSize size, Handle handle, ConstraintContext context) =>
      followedBy(item.constraints ?? const [])
          .fold(size, (size, constraint) => constraint.constrainSize(item, size, handle, context));
}

const _maxGridRows = 10000.0;

double _bounded(double value, double lower, double upper) {
  if (value == double.infinity) return upper;
  return value.isFinite ? max(lower, min(value, upper)) : lower;
}

double _length(double value, double upper) {
  if (value == double.infinity) return upper;
  return !value.isFinite || value <= 0 ? 1 : min(value, upper);
}

double? _minimum(double? value, double upper) {
  if (value == null) return null;
  if (value == double.infinity) return upper;
  return value.isFinite ? min(value, upper) : 1;
}

double? _maximum(double? value, double? minimum) {
  if (value == null) return null;
  final lower = minimum ?? 0;
  final raised = value.isNaN || value < lower ? lower : value;
  return raised > 0 ? raised : max(1, minimum ?? 1);
}

Limits _boundLimits(Limits limits, double widthLimit, double rowLimit) {
  final minW = _minimum(limits.minW, widthLimit);
  final minH = _minimum(limits.minH, rowLimit);
  return (minW: minW, maxW: _maximum(limits.maxW, minW), minH: minH, maxH: _maximum(limits.maxH, minH));
}

/// The layout within the bounds of the grid, or the layout itself when it is already.
Layout boundLayout(Layout layout, double cols, double maxRows) {
  final double widthLimit = cols.isFinite ? max(1, cols) : 1;
  final double rowLimit = maxRows.isFinite ? max(1, min(_maxGridRows, maxRows)) : _maxGridRows;
  Layout? copy;
  for (final (index, item) in layout.indexed) {
    final w = _length(item.w, widthLimit);
    final h = _length(item.h, rowLimit);
    final x = _bounded(item.x, 0, widthLimit - w);
    final y = item.y == double.infinity ? item.y : _bounded(item.y, 0, rowLimit);
    final limits = _boundLimits(item.limits, widthLimit, rowLimit);
    if (x == item.x && y == item.y && w == item.w && h == item.h && limits == item.limits) continue;
    copy ??= layout.toList();
    copy[index] = item.copyWith(x: x, y: y, w: w, h: h, limits: limits);
  }
  return copy ?? layout;
}
