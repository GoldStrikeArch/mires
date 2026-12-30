import '../element/element.dart';

/// The eight handles around a selection.
enum Handle {
  n,
  s,
  e,
  w,
  ne,
  nw,
  se,
  sw;

  bool get movesEast => this == e || this == ne || this == se;
  bool get movesWest => this == w || this == nw || this == sw;
  bool get movesNorth => this == n || this == ne || this == nw;
  bool get movesSouth => this == s || this == se || this == sw;
  bool get isHorizontal => movesEast || movesWest;
  bool get isVertical => movesNorth || movesSouth;
  bool get isCorner => isHorizontal && isVertical;
}

/// The modifier keys.
typedef Modifiers = ({bool discreteAngle, bool fromCenter, bool keepRatio});

/// An element, and what it was when the gesture began.
typedef Target = ({Element latest, Element original});

List<Target> withOriginals(List<Element> elements, ElementMap originals) => [
  for (final element in elements)
    if (originals[element.id] case final original?)
      (latest: element, original: original),
];
