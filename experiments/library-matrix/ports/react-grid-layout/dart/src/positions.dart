// core/calculate and core/position: between grid units and pixels.
import 'dart:js_interop';
import 'dart:math';

import 'dom.dart';
import 'model.dart';

/// JavaScript's rounding: halves go up, and any double is allowed.
@JS('Math.round')
external double round(double value);

double clampTo(double value, double lower, double upper) => max(min(value, upper), lower);

double columnWidth(double cols, double containerWidth, double margin, double padding) =>
    (containerWidth - margin * (cols - 1) - padding * 2) / cols;

double unitsToPixels(double units, double unitSize, double margin) =>
    units.isFinite ? round(unitSize * units + max(0, units - 1) * margin) : units;

extension Pixels on Geometry {
  double get colWidth => columnWidth(cols, containerWidth, margin.x, containerPadding.x);

  /// Where an item is while nothing moves it. A gap between neighbours is always one margin wide,
  /// whatever the rounding.
  Rect restingRect(Cell at, GridSize size) {
    double span(double units, double start, double length, double unitSize, double margin, double padding) {
      final pixels = unitsToPixels(length, unitSize, margin);
      if (!length.isFinite) return pixels;
      final gap = round((unitSize + margin) * (units + length) + padding) - start - pixels;
      return gap != margin ? pixels + (gap - margin) : pixels;
    }

    final colWidth = this.colWidth;
    final top = round((rowHeight + margin.y) * at.y + containerPadding.y);
    final left = round((colWidth + margin.x) * at.x + containerPadding.x);
    final width = span(at.x, left, size.w, colWidth, margin.x, containerPadding.x);
    final height = span(at.y, top, size.h, rowHeight, margin.y, containerPadding.y);
    final isRtl = direction == Direction.rtl;
    return (left: isRtl ? round(containerWidth) - left - width : left, top: top, width: width, height: height);
  }

  Extent extentOf(GridSize size) => (
        width: unitsToPixels(size.w, colWidth, margin.x),
        height: unitsToPixels(size.h, rowHeight, margin.y),
      );

  /// The rect of an item that follows the pointer.
  Rect draggedRect(Point at, GridSize size) {
    final Extent(:width, :height) = extentOf(size);
    return (left: round(at.left), top: round(at.top), width: width, height: height);
  }

  Cell cellAt(Point at, double w) {
    final colWidth = this.colWidth;
    final logicalLeft =
        direction == Direction.rtl ? containerWidth - at.left - unitsToPixels(w, colWidth, margin.x) : at.left;
    return (
      x: round((logicalLeft - containerPadding.x) / (colWidth + margin.x)),
      y: round((at.top - containerPadding.y) / (rowHeight + margin.y)),
    );
  }

  GridSize sizeOf(Rect rect) => (
        w: max(1, round((rect.width + margin.x) / (colWidth + margin.x))),
        h: max(1, round((rect.height + margin.y) / (rowHeight + margin.y))),
      );
}

Rect roundedRect(Rect rect) =>
    (left: round(rect.left), top: round(rect.top), width: round(rect.width), height: round(rect.height));

Rect resizeInDirection(Handle handle, Rect current, Extent size, double containerWidth) {
  var Rect(:left, :top) = current;
  var Extent(:width, :height) = size;
  if (handle.isEast) {
    if (current.left + width > containerWidth) width = current.width;
    left = max(0, left);
  } else if (handle.isWest) {
    final right = current.left + current.width;
    left = right - width;
    if (left < 0) {
      left = 0;
      width = right;
    }
    top = max(0, top);
  }
  if (handle.isNorth) top = current.top - (height - current.height);
  if (handle.isNorth || handle.isSouth) {
    if (top < 0) height = current.height;
    top = max(0, top);
  }
  return (left: left, top: top, width: width, height: height);
}

enum PositionType { transform, absolute }

final class PositionStrategy {
  final PositionType type;
  final double scale;
  final Style Function(Rect rect) calcStyle;
  final Point Function(Point client, Point offset)? calcDragPosition;

  const PositionStrategy(this.type, this.calcStyle, {this.scale = 1, this.calcDragPosition});
}

/// A number as JavaScript writes it: Dart prints negative zero as -0.0.
String px(double value) => '${value + 0.0}px';

Style _transformStyle(Rect rect) {
  final translate = 'translate(${px(rect.left)},${px(rect.top)})';
  return Style.transform(
    transform: translate,
    webkitTransform: translate,
    mozTransform: translate,
    msTransform: translate,
    oTransform: translate,
    width: px(rect.width),
    height: px(rect.height),
    position: 'absolute',
  );
}

Style _topLeftStyle(Rect rect) => Style.topLeft(
      top: px(rect.top),
      left: px(rect.left),
      width: px(rect.width),
      height: px(rect.height),
      position: 'absolute',
    );

const transformStrategy = PositionStrategy(PositionType.transform, _transformStyle);
const absoluteStrategy = PositionStrategy(PositionType.absolute, _topLeftStyle);

PositionStrategy scaledStrategy(double scale) => PositionStrategy(
      PositionType.transform,
      _transformStyle,
      scale: scale,
      calcDragPosition: (client, offset) =>
          (left: (client.left - offset.left) / scale, top: (client.top - offset.top) / scale),
    );
