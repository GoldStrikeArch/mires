// A running hash of the scene, kept unsigned. The result is reported as int32.

import '../element/element.dart';
import '../geometry/platform.dart';

int _signed(int hash) => (hash & 0x7fffffff) - (hash & 0x80000000);

int _mix(int hash, int value) => (imul(hash, 31) + value) & 0xffffffff;

int _mixText(int hash, String text) => text.codeUnits.fold(hash, _mix);

int _mixNumber(int hash, double value) => _mix(hash, (value * 256).floor());

int _placement(int hash, Element element) {
  final Element(:x, :y, :width, :height, :angle) = element;
  final geometry = [
    x,
    y,
    width,
    height,
    angle,
  ].fold(_mixText(hash, element.id), _mixNumber);
  return _mix(geometry, element.version);
}

int hashPlacements(List<Element> elements) =>
    _signed(elements.fold(17, _placement));

int hashScene(List<Element> elements) => _signed(
  elements.fold(17, (hash, element) {
    hash = _mixText(_placement(hash, element), element.index ?? '');
    hash = _mix(hash, element.versionNonce);
    hash = _mix(hash, element.isDeleted ? 1 : 0);
    hash = _mix(hash, element.strokeWidth);
    hash = _mix(hash, element.roundness.code);
    hash = _mixText(hash, element.backgroundColor);
    hash = element.groupIds.fold(hash, _mixText);
    return element.points.fold(
      hash,
      (hash, point) => _mixNumber(_mixNumber(hash, point.x), point.y),
    );
  }),
);
