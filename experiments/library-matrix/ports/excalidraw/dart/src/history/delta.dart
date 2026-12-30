// The element half of element/delta.ts: what changed between two states of the
// scene, in both directions, and how to apply it to a later state.

import '../element/element.dart';
import '../element/seeded_random.dart';
import '../element/update.dart';
import '../scene/order.dart';
import '../scene/scene.dart';
import 'side.dart';

/// The properties before and after a change.
final class Delta {
  final Update deleted;
  final Update inserted;

  const Delta({required this.deleted, required this.inserted});

  Delta get inverse => Delta(deleted: inserted, inserted: deleted);
}

typedef _Deltas = Map<String, Delta>;

_Deltas _inverse(_Deltas deltas) =>
    deltas.map((id, delta) => MapEntry(id, delta.inverse));

/// Deltas by element. Which map an element is in depends on what happens to
/// `isDeleted`.
final class Changes {
  final _Deltas _added;
  final _Deltas _removed;
  final _Deltas _updated;

  Changes._(this._added, this._removed, this._updated);

  factory Changes.between(ElementMap previous, ElementMap next) {
    final changes = Changes._({}, {}, {});
    for (final element in previous.values) {
      if (!next.containsKey(element.id)) {
        changes._removed[element.id] = Delta(
          deleted: everythingOf(element, isDeleted: false),
          inserted: _gone(element.version + 1),
        );
      }
    }
    for (final element in next.values) {
      final before = previous[element.id];
      if (before == null) {
        changes._added[element.id] = Delta(
          deleted: _gone(element.version - 1),
          inserted: everythingOf(element, isDeleted: false),
        );
      } else if (before.versionNonce != element.versionNonce) {
        final kind = changes._kind(before.isDeleted, element.isDeleted);
        kind[element.id] = Delta(
          deleted: differences(before, element),
          inserted: differences(element, before),
        );
      }
    }
    return changes;
  }

  bool get isEmpty => _added.isEmpty && _removed.isEmpty && _updated.isEmpty;

  /// The changes that lead back.
  Changes get inverse =>
      Changes._(_inverse(_removed), _inverse(_added), _inverse(_updated));

  Iterable<MapEntry<String, Delta>> get _deltas =>
      [_added, _removed, _updated].expand((deltas) => deltas.entries);

  /// Updates both sides of each delta to the elements before and after it was
  /// applied.
  Changes applyLatest(ElementMap previous, ElementMap next) {
    Update latest(Update side, Element? element) =>
        element == null ? side : refresh(side, element);
    final changes = Changes._({}, {}, {});
    for (final MapEntry(key: id, value: delta) in _deltas) {
      final deleted = latest(delta.deleted, previous[id]);
      final inserted = latest(delta.inserted, next[id]);
      if (isInnerDifferent(deleted, inserted)) {
        final kind = changes._kind(
          deleted.isDeleted ?? false,
          inserted.isDeleted ?? false,
        );
        kind[id] = Delta(deleted: deleted, inserted: inserted);
      }
    }
    return changes;
  }

  /// Applies the changes to new versions of the elements. Also tells whether
  /// anything shows. The scene keeps its deleted elements, so every element of a
  /// delta is there.
  (ElementMap, bool) applyTo(ElementMap elements) {
    final next = {...elements};
    final application = _Application();
    for (final MapEntry(key: id, value: delta) in _deltas) {
      if (next[id] case final element?) {
        next[id] = application.apply(element, delta);
      }
    }
    final ordered = application.reorder(next);
    // The package makes a scene here to update bindings with. There are none,
    // but it also checks all indices and takes a random number for its nonce.
    Scene([...ordered.values]);
    return (ordered, application.isVisible);
  }

  _Deltas _kind(bool wasDeleted, bool isDeleted) =>
      switch ((wasDeleted, isDeleted)) {
        (true, false) => _added,
        (false, true) => _removed,
        _ => _updated,
      };
}

/// The other side of a delta that creates or removes an element.
Update _gone(int version) =>
    Update(isDeleted: true, version: version, versionNonce: nextNonce());

/// What is known while changes are applied.
final class _Application {
  bool isVisible = false;
  bool _isReordered = false;
  final _changed = <String>{};

  Element apply(Element element, Delta delta) {
    // A change that is undone is a new change, so it gets a version of its own.
    final side = without(delta.inserted, version: true);
    isVisible = isVisible || _isVisibleChange(element, side);
    _isReordered = _isReordered || delta.deleted.index != delta.inserted.index;
    _changed.add(element.id);
    return element.updated(side);
  }

  /// Sorts the elements by their index and repairs the indices of the changed
  /// ones that moved.
  ElementMap reorder(ElementMap elements) {
    if (!_isReordered) return elements;
    final unordered = [...elements.values];
    final ordered = [...unordered]..sort(compareByIndex);
    final moved = toMap([
      for (final (i, element) in unordered.indexed)
        if (!identical(element, ordered[i]) && _changed.contains(element.id))
          element,
    ]);
    if (moved.isNotEmpty) isVisible = true;
    syncMovedIndices(ordered, moved);
    return toMap(ordered);
  }

  /// Would the change show? A new index alone does not.
  bool _isVisibleChange(Element element, Update side) => switch ((
    element.isDeleted,
    side.isDeleted,
  )) {
    (true, final isDeleted) => isDeleted == false,
    (false, true) => true,
    _ => isInnerDifferent(everythingOf(element), without(side, index: true)),
  };
}
