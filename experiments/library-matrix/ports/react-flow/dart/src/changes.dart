// changes/{index,apply,utils}.ts of @xyflow/system.
import 'model.dart';

enum ChangeType { add, position, select, data, remove }

sealed class Change<E> {
  final String id;
  const Change(this.id);
  ChangeType get type;
}

final class AddChange<E> extends Change<E> {
  final E item;
  const AddChange(super.id, this.item);
  @override
  ChangeType get type => ChangeType.add;
}

final class PositionChange extends Change<FlowNode> {
  final XYPosition position;
  final bool dragging;
  const PositionChange(super.id, this.position, this.dragging);
  @override
  ChangeType get type => ChangeType.position;
}

final class SelectionChange<E> extends Change<E> {
  final bool selected;
  const SelectionChange(super.id, this.selected);
  @override
  ChangeType get type => ChangeType.select;
}

final class DataChange extends Change<FlowNode> {
  final NodeData data;
  const DataChange(super.id, this.data);
  @override
  ChangeType get type => ChangeType.data;
}

final class RemoveChange<E> extends Change<E> {
  const RemoveChange(super.id);
  @override
  ChangeType get type => ChangeType.remove;
}

abstract base class Changeset<E extends FlowElement> {
  final List<bool> _changeTypes = List.filled(ChangeType.values.length, false);
  final Map<String, List<Change<E>>> _changeMap = {};
  final Map<String, AddChange<E>> _addChanges = {};

  Changeset(List<Change<E>> changes) {
    add(changes);
  }

  E _copy(E element);
  void _applyChange(E element, Change<E> change);

  void add(List<Change<E>> changes) {
    for (final change in changes) {
      _changeTypes[change.type.index] = true;
      if (change is AddChange<E>) {
        _addChanges[change.id] = change;
        continue;
      }
      final existing = _changeMap[change.id];
      if (existing != null) {
        existing.add(change);
      } else {
        _changeMap[change.id] = [change];
      }
    }
  }

  List<Change<E>> getForElement(String id) => _changeMap[id] ?? const [];

  List<E> getNewElements() => [for (final change in _addChanges.values) change.item];

  List<E> applyTo(List<E> previousElements) {
    final newElements = <E>[];
    final addedElements = getNewElements();
    final addedIds = {for (final element in addedElements) element.id};

    void applyAll(List<E> elements, {required bool isPrevious}) {
      elementsLoop:
      for (final element in elements) {
        if (!isPrevious && !addedIds.contains(element.id)) continue;
        final elementChanges = getForElement(element.id);
        if (elementChanges.isEmpty) {
          newElements.add(element);
          addedIds.remove(element.id);
          continue;
        }
        final updated = _copy(element);
        for (final change in elementChanges) {
          if (change.type == ChangeType.remove) {
            addedIds.remove(element.id);
            continue elementsLoop;
          }
          _applyChange(updated, change);
        }
        newElements.add(updated);
        addedIds.remove(element.id);
      }
    }

    applyAll(previousElements, isPrevious: true);
    applyAll(addedElements, isPrevious: false);
    return newElements;
  }
}

final class NodeChangeset extends Changeset<FlowNode> {
  NodeChangeset(super.changes);

  @override
  FlowNode _copy(FlowNode element) => FlowNode.copy(element);

  @override
  void _applyChange(FlowNode element, Change<FlowNode> change) {
    switch (change) {
      case SelectionChange(:final selected):
        element.selected = selected;
      case PositionChange(:final position, :final dragging):
        element.position = position;
        element.dragging = dragging;
      case DataChange(:final data):
        element.data = NodeData(data.label);
      case AddChange() || RemoveChange():
        break;
    }
  }
}

final class EdgeChangeset extends Changeset<FlowEdge> {
  EdgeChangeset(super.changes);

  @override
  FlowEdge _copy(FlowEdge element) => FlowEdge.copy(element);

  @override
  void _applyChange(FlowEdge element, Change<FlowEdge> change) {
    if (change is SelectionChange<FlowEdge>) element.selected = change.selected;
  }
}

List<SelectionChange<E>> getSelectionChanges<E>(Map<String, FlowElement> items, Set<String> selectedIds) {
  final changes = <SelectionChange<E>>[];
  for (final item in items.values) {
    final willBeSelected = selectedIds.contains(item.id);
    final selected = item.selected;
    if (!(selected == null && !willBeSelected) && selected != willBeSelected) {
      changes.add(SelectionChange(item.id, willBeSelected));
    }
  }
  return changes;
}
