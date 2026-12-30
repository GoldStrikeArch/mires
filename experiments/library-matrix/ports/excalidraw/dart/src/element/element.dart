import '../geometry/bounds.dart';
import '../geometry/point.dart';
import 'seeded_random.dart';
import 'update.dart';

enum Kind { rectangle, diamond, ellipse, line, arrow, freedraw, selection }

enum StrokeStyle { solid, dashed, dotted }

/// The package's roundness types; [sharp] is its null.
enum Roundness {
  sharp(0),
  proportional(2),
  adaptive(3);

  final int code;

  const Roundness(this.code);
}

/// Elements by id, in the order of insertion.
typedef ElementMap = Map<String, Element>;

ElementMap toMap(Iterable<Element> elements) => {
  for (final element in elements) element.id: element,
};

/// An element that the scene, its maps and a gesture share. A gesture changes
/// geometry in place, and a reordering the index; any other change makes a new
/// element. Elements are compared by identity.
final class Element {
  final String id;
  final Kind kind;
  final String strokeColor;
  final String backgroundColor;
  final String fillStyle;
  final int strokeWidth;
  final StrokeStyle strokeStyle;
  final int roughness;
  final int opacity;
  final Roundness roundness;
  final List<String> groupIds;
  final int seed;
  final bool isDeleted;
  double _x;
  double _y;
  double _width;
  double _height;
  double _angle;
  List<Point> _points;
  String? _index;
  int _version;
  int _versionNonce;

  Element({
    required this.id,
    required this.kind,
    required double x,
    required double y,
    required double width,
    required double height,
    double angle = 0,
    this.strokeColor = '#1e1e1e',
    this.backgroundColor = 'transparent',
    this.fillStyle = 'solid',
    this.strokeWidth = 2,
    this.strokeStyle = StrokeStyle.solid,
    this.roughness = 1,
    this.opacity = 100,
    this.roundness = Roundness.sharp,
    this.groupIds = const [],
    String? index,
    int? seed,
    int version = 1,
    int versionNonce = 0,
    this.isDeleted = false,
    List<Point> points = const [],
  }) : seed = seed ?? nextNonce(),
       _x = x,
       _y = y,
       _width = width,
       _height = height,
       _angle = angle,
       _points = points,
       _index = index,
       _version = version,
       _versionNonce = versionNonce;

  double get x => _x;
  double get y => _y;
  double get width => _width;
  double get height => _height;
  double get angle => _angle;

  /// Relative to the position; empty for boxes.
  List<Point> get points => _points;
  String? get index => _index;
  int get version => _version;
  int get versionNonce => _versionNonce;

  Point get position => Point(_x, _y);
  bool get isLinear => kind == .line || kind == .arrow;
  bool get hasPoints => isLinear || kind == .freedraw;

  bool get isTransparent =>
      (backgroundColor.length == 5 && backgroundColor.endsWith('0')) ||
      (backgroundColor.length == 9 && backgroundColor.endsWith('00')) ||
      backgroundColor == 'transparent';

  Element copyWith({
    double? x,
    double? y,
    double? width,
    double? height,
    double? angle,
    List<Point>? points,
    String? backgroundColor,
    int? strokeWidth,
    Roundness? roundness,
    List<String>? groupIds,
    String? index,
    bool? isDeleted,
    int? version,
    int? versionNonce,
  }) => Element(
    id: id,
    kind: kind,
    x: x ?? _x,
    y: y ?? _y,
    width: width ?? _width,
    height: height ?? _height,
    angle: angle ?? _angle,
    strokeColor: strokeColor,
    backgroundColor: backgroundColor ?? this.backgroundColor,
    fillStyle: fillStyle,
    strokeWidth: strokeWidth ?? this.strokeWidth,
    strokeStyle: strokeStyle,
    roughness: roughness,
    opacity: opacity,
    roundness: roundness ?? this.roundness,
    groupIds: groupIds ?? this.groupIds,
    index: index ?? _index,
    seed: seed,
    version: version ?? _version,
    versionNonce: versionNonce ?? _versionNonce,
    isDeleted: isDeleted ?? this.isDeleted,
    points: points ?? _points,
  );

  /// A copy that shares no list with the element.
  Element deepCopy() => copyWith(
    groupIds: [...groupIds],
    points: [for (final Point(:x, :y) in _points) Point(x, y)],
  );

  /// `mutateElement`: changes the element itself, and its version if anything
  /// is different. Only gestures and the order use it, and they change nothing
  /// but geometry and the index.
  void mutate(Update update) {
    final points = update.points;
    final size = points == null ? null : sizeOf(points);
    // An equal value is not assigned, because it could change 0 to -0.
    double next(double? value, double current) =>
        value == null || value == current ? current : value;
    final x = next(update.x, _x);
    final y = next(update.y, _y);
    final width = next(update.width ?? size?.$1, _width);
    final height = next(update.height ?? size?.$2, _height);
    final angle = next(update.angle, _angle);
    final index = update.index ?? _index;
    final hasNewPoints = points != null && !_samePoints(_points, points);
    if (x == _x &&
        y == _y &&
        width == _width &&
        height == _height &&
        angle == _angle &&
        index == _index &&
        !hasNewPoints) {
      return;
    }
    _x = x;
    _y = y;
    _width = width;
    _height = height;
    _angle = angle;
    _index = index;
    if (hasNewPoints) _points = points;
    _version++;
    _versionNonce = nextNonce();
  }

  /// `newElementWith`: a new version of the element, or the element itself
  /// without a change.
  Element updated(Update update) => !update.changes(this)
      ? this
      : copyWith(
          x: update.x,
          y: update.y,
          width: update.width,
          height: update.height,
          angle: update.angle,
          points: update.points,
          backgroundColor: update.backgroundColor,
          strokeWidth: update.strokeWidth,
          roundness: update.roundness,
          groupIds: update.groupIds,
          index: update.index,
          isDeleted: update.isDeleted,
          version: update.version ?? _version + 1,
          versionNonce: update.versionNonce ?? nextNonce(),
        );
}

/// Like the package, never looks at the first point.
bool _samePoints(List<Point> a, List<Point> b) {
  if (a.length != b.length) return false;
  for (var i = a.length - 1; i > 0; i--) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

/// The width and the height of the box around the points.
(double, double) sizeOf(List<Point> points) {
  final bounds = Bounds.of(points);
  return (bounds.width, bounds.height);
}
