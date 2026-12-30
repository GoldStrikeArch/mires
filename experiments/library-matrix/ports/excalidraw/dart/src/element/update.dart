import '../geometry/point.dart';
import 'element.dart';

/// Some properties of an element: a change to it, or one side of a delta. Null
/// leaves a property out.
final class Update {
  final double? x;
  final double? y;
  final double? width;
  final double? height;
  final double? angle;
  final List<Point>? points;
  final String? backgroundColor;
  final int? strokeWidth;
  final Roundness? roundness;
  final List<String>? groupIds;
  final String? index;
  final bool? isDeleted;
  final int? version;
  final int? versionNonce;

  const Update({
    this.x,
    this.y,
    this.width,
    this.height,
    this.angle,
    this.points,
    this.backgroundColor,
    this.strokeWidth,
    this.roundness,
    this.groupIds,
    this.index,
    this.isDeleted,
    this.version,
    this.versionNonce,
  });

  /// Lists and a roundness count as a change even when they are equal, as
  /// objects do in the package.
  bool changes(Element element) =>
      (x != null && x != element.x) ||
      (y != null && y != element.y) ||
      (width != null && width != element.width) ||
      (height != null && height != element.height) ||
      (angle != null && angle != element.angle) ||
      points != null ||
      (backgroundColor != null && backgroundColor != element.backgroundColor) ||
      (strokeWidth != null && strokeWidth != element.strokeWidth) ||
      (roundness != null &&
          (roundness != .sharp || element.roundness != .sharp)) ||
      groupIds != null ||
      (index != null && index != element.index) ||
      (isDeleted != null && isDeleted != element.isDeleted) ||
      (version != null && version != element.version) ||
      (versionNonce != null && versionNonce != element.versionNonce);
}
