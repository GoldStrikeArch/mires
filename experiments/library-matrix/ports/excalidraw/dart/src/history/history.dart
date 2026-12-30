// Undo and redo over the element deltas, as in history.mjs of the reference, and
// the snapshots of element/store.ts that the deltas are made from.

import '../element/element.dart';
import '../element/update.dart';
import '../scene/scene.dart';
import 'delta.dart';

final class History {
  final Scene _scene;
  final _undo = <Changes>[];
  final _redo = <Changes>[];
  ElementMap _snapshot;

  History(this._scene) : _snapshot = _capture({}, _scene.byId);

  int get undoDepth => _undo.length;
  int get redoDepth => _redo.length;

  bool undo() => _travel(_undo, _redo);
  bool redo() => _travel(_redo, _undo);

  void record() {
    final next = _capture(_snapshot, _scene.byId);
    if (identical(next, _snapshot)) return;
    final changes = Changes.between(_snapshot, next);
    _snapshot = next;
    if (changes.isEmpty) return;
    _undo.add(changes.inverse);
    _redo.clear();
  }

  /// Goes through the entries of one stack until something shows, and puts their
  /// inverse on the other stack.
  bool _travel(List<Changes> from, List<Changes> to) {
    if (from.isEmpty) return false;
    var elements = _scene.byId;
    var isVisible = false;
    while (!isVisible && from.isNotEmpty) {
      final changes = from.removeLast();
      (elements, isVisible) = changes.applyTo(elements);
      final next = _capture(_snapshot, elements);
      final latest = changes.applyLatest(_snapshot, next);
      to.add((latest.isEmpty ? changes : latest).inverse);
      _snapshot = next;
    }
    _scene.replaceAll([...elements.values]);
    return true;
  }
}

/// A snapshot of the elements that shares the copies of unchanged ones with the
/// previous snapshot; the previous snapshot itself if nothing changed.
ElementMap _capture(ElementMap previous, ElementMap elements) {
  final changed = toMap([
    for (final element in previous.values)
      if (!elements.containsKey(element.id))
        element.updated(const Update(isDeleted: true)),
    for (final element in elements.values)
      if ((previous[element.id]?.version ?? 0) < element.version) element,
  ]);
  if (changed.isEmpty) return previous;
  final snapshot = {...previous};
  for (final element in changed.values) {
    snapshot[element.id] = element.deepCopy();
  }
  return snapshot;
}
