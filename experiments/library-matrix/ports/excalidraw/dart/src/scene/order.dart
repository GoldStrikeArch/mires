// element/fractionalIndex.ts: keeps the index of every element in line with the
// array order.

import '../element/element.dart';
import '../element/update.dart';
import 'order_key.dart';

/// Elements without a valid index, and the positions of the elements that bound
/// them.
typedef _Gap = ({int lower, List<int> positions, int upper});

/// An index that bounds a gap, and where it is.
typedef _Bound = ({String? index, int position});

typedef _Indices = Map<String, (Element, String)>;

int compareByIndex(Element a, Element b) => switch ((a.index, b.index)) {
  (final x?, final y?) when x != y => x.compareTo(y),
  _ => a.id.compareTo(b.id),
};

/// Gives a new index to every element whose index does not fit its position.
void syncInvalidIndices(List<Element> elements) =>
    _assign(_generate(elements, _invalidGaps(elements)));

/// Gives new indices to the moved elements only; to every wrong one if that is
/// not enough.
void syncMovedIndices(List<Element> elements, ElementMap moved) {
  try {
    final indices = _generate(elements, _movedGaps(elements, moved));
    if (_areValid([
      for (final element in elements)
        switch (indices[element.id]) {
          (_, final index) => element.copyWith(index: index),
          null => element,
        },
    ])) {
      return _assign(indices);
    }
  } on InvalidKeyException {
    // Falls through to the repair of all indices.
  }
  syncInvalidIndices(elements);
}

bool _isValid(String? index, String? predecessor, String? successor) =>
    index != null &&
    (predecessor == null || predecessor.compareTo(index) < 0) &&
    (successor == null || index.compareTo(successor) < 0);

/// Is [candidate] a tighter lower bound, or a later upper bound?
bool _isBeyond(String? candidate, String? bound) =>
    candidate != null && (bound == null || candidate.compareTo(bound) > 0);

String? _indexAt(List<Element> elements, int position) =>
    position >= 0 && position < elements.length
    ? elements[position].index
    : null;

bool _areValid(List<Element> elements) => elements.indexed.every((entry) {
  final (i, element) = entry;
  return _isValid(
    element.index,
    _indexAt(elements, i - 1),
    _indexAt(elements, i + 1),
  );
});

List<int> _range(int start, int end) => [
  for (var position = start; position < end; position++) position,
];

List<_Gap> _movedGaps(List<Element> elements, ElementMap moved) {
  bool isMoved(int position) =>
      position < elements.length && moved.containsKey(elements[position].id);
  final gaps = <_Gap>[];
  var position = 0;
  while (position < elements.length) {
    if (!isMoved(position)) {
      position++;
      continue;
    }
    final start = position;
    while (isMoved(position)) {
      position++;
    }
    gaps.add((
      lower: start - 1,
      positions: _range(start, position),
      upper: position,
    ));
  }
  return gaps;
}

// The bounds are searched from the last ones that were found.
_Bound _lowerBound(List<Element> elements, int last, int position) {
  final bound = _indexAt(elements, last);
  final candidate = _indexAt(elements, position - 1);
  return _isBeyond(candidate, bound)
      ? (index: candidate, position: position - 1)
      : (index: bound, position: last);
}

_Bound _upperBound(List<Element> elements, int last, int position) {
  final bound = _indexAt(elements, last);
  if (bound != null && position < last) return (index: bound, position: last);
  var next = last + 1;
  while (next < elements.length) {
    final candidate = _indexAt(elements, next);
    if (_isBeyond(candidate, bound)) return (index: candidate, position: next);
    next++;
  }
  return (index: null, position: next);
}

List<_Gap> _invalidGaps(List<Element> elements) {
  final gaps = <_Gap>[];
  _Bound lower = (index: null, position: -1);
  _Bound upper = (index: null, position: 0);
  var position = 0;
  bool fits(_Bound lower, _Bound upper) =>
      _isValid(elements[position].index, lower.index, upper.index);
  while (position < elements.length) {
    lower = _lowerBound(elements, lower.position, position);
    upper = _upperBound(elements, upper.position, position);
    if (fits(lower, upper)) {
      position++;
      continue;
    }
    final start = position++;
    final first = lower.position;
    while (position < elements.length) {
      final nextLower = _lowerBound(elements, lower.position, position);
      final nextUpper = _upperBound(elements, upper.position, position);
      if (fits(nextLower, nextUpper)) break;
      lower = nextLower;
      upper = nextUpper;
      position++;
    }
    gaps.add((
      lower: first,
      positions: _range(start, position),
      upper: upper.position,
    ));
  }
  return gaps;
}

/// New indices for the elements in the gaps, by id and in the order of the
/// gaps.
_Indices _generate(List<Element> elements, List<_Gap> gaps) {
  final _Indices indices = {};
  for (final (:lower, :positions, :upper) in gaps) {
    final keys = keysBetween(
      _indexAt(elements, lower),
      _indexAt(elements, upper),
      positions.length,
    );
    for (final (i, key) in keys.indexed) {
      final element = elements[positions[i]];
      indices[element.id] = (element, key);
    }
  }
  return indices;
}

void _assign(_Indices indices) {
  for (final (element, index) in indices.values) {
    element.mutate(Update(index: index));
  }
}
