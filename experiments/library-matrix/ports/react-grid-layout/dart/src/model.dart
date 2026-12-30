// The types of react-grid-layout. Grid units are doubles: `y` may be infinite and authored geometry
// may be fractional.
import 'constraints.dart';

enum Handle {
  n('Resize north'),
  s('Resize south'),
  e('Resize east'),
  w('Resize west'),
  ne('Resize northeast'),
  nw('Resize northwest'),
  se('Resize southeast'),
  sw('Resize southwest');

  const Handle(this.label);
  final String label;

  bool get isNorth => this == n || this == ne || this == nw;
  bool get isSouth => this == s || this == se || this == sw;
  bool get isEast => this == e || this == ne || this == se;
  bool get isWest => this == w || this == nw || this == sw;

  Handle get mirrored => switch (this) {
        n => n,
        s => s,
        e => w,
        w => e,
        ne => nw,
        nw => ne,
        se => sw,
        sw => se,
      };
}

typedef Cell = ({double x, double y});
typedef GridSize = ({double w, double h});

/// The size limits of an item, in grid units.
typedef Limits = ({double? minW, double? maxW, double? minH, double? maxH});
const Limits noLimits = (minW: null, maxW: null, minH: null, maxH: null);

/// An item of a layout. Shared and mutable, as in the original: compaction moves the items of its
/// input.
final class LayoutItem {
  final String i;
  double x, y, w, h;
  final Limits limits;
  bool moved;
  final bool isStatic;
  final bool? isDraggable, isResizable, isBounded;
  final List<Handle>? resizeHandles;
  final List<Constraint>? constraints;

  LayoutItem(
    this.i,
    this.x,
    this.y,
    this.w,
    this.h, {
    this.limits = noLimits,
    this.moved = false,
    this.isStatic = false,
    this.isDraggable,
    this.isResizable,
    this.isBounded,
    this.resizeHandles,
    this.constraints,
  });

  LayoutItem copyWith({
    double? x,
    double? y,
    double? w,
    double? h,
    Limits? limits,
    bool? isStatic,
    bool? isDraggable,
    bool? isResizable,
    bool? isBounded,
    List<Handle>? resizeHandles,
    List<Constraint>? constraints,
  }) =>
      LayoutItem(
        i,
        x ?? this.x,
        y ?? this.y,
        w ?? this.w,
        h ?? this.h,
        limits: limits ?? this.limits,
        moved: moved,
        isStatic: isStatic ?? this.isStatic,
        isDraggable: isDraggable ?? this.isDraggable,
        isResizable: isResizable ?? this.isResizable,
        isBounded: isBounded ?? this.isBounded,
        resizeHandles: resizeHandles ?? this.resizeHandles,
        constraints: constraints ?? this.constraints,
      );

  /// Whether nothing can move it: a static item may be draggable all the same.
  bool get isFixed => isStatic && isDraggable != true;
}

/// Layouts are compared by identity, too.
typedef Layout = List<LayoutItem>;

enum CompactType { vertical, horizontal, free }

typedef Compact = Layout Function(Layout layout, double cols);

final class Compactor {
  final CompactType type;
  final bool allowOverlap, preventCollision;
  final Compact compact;

  const Compactor(this.type, this.compact, {this.allowOverlap = false, this.preventCollision = false});

  bool isSame(Compactor other) =>
      identical(this, other) ||
      type == other.type &&
          allowOverlap == other.allowOverlap &&
          preventCollision == other.preventCollision &&
          compact == other.compact;
}

enum Direction { ltr, rtl }

/// Horizontal and vertical pixels.
final class Spacing {
  final double x, y;
  const Spacing(this.x, this.y);
}

final class Geometry {
  final double cols, maxRows, rowHeight, containerWidth;
  final Spacing margin, containerPadding;
  final Direction direction;

  const Geometry({
    required this.cols,
    required this.maxRows,
    required this.rowHeight,
    required this.containerWidth,
    required this.margin,
    required this.containerPadding,
    required this.direction,
  });

  bool isSame(Geometry other) =>
      cols == other.cols &&
      rowHeight == other.rowHeight &&
      containerWidth == other.containerWidth &&
      maxRows == other.maxRows &&
      identical(margin, other.margin) &&
      identical(containerPadding, other.containerPadding) &&
      direction == other.direction;
}

// Pixels.
typedef Point = ({double left, double top});
typedef Extent = ({double width, double height});
typedef Rect = ({double left, double top, double width, double height});

final class Placeholder {
  final String i;
  final double x, y, w, h;

  Placeholder(this.i, this.x, this.y, this.w, this.h);
  Placeholder.of(LayoutItem item) : this(item.i, item.x, item.y, item.w, item.h);

  bool isSame(Placeholder other) => i == other.i && x == other.x && y == other.y && w == other.w && h == other.h;
}
