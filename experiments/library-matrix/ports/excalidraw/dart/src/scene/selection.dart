// element/selection.ts and element/groups.ts: which elements and groups are
// selected.

import '../element/element.dart';
import '../element/element_bounds.dart';

final class Selection {
  final Set<String> elementIds;

  /// A group is false when only one element of it is left.
  final Map<String, bool> _groupIds;

  const Selection([this.elementIds = const {}, this._groupIds = const {}]);

  /// Selects these elements, and everything in the outermost groups that they
  /// are in.
  factory Selection.ofElements(
    Set<String> ids,
    List<Element> visible,
    Selection previous,
  ) {
    Set<String> keep(Set<String> next) =>
        next.length == previous.elementIds.length &&
            next.every(previous.elementIds.contains)
        ? previous.elementIds
        : next;
    final selected = selectedElements(visible, ids);
    if (selected.isEmpty) return Selection(keep(ids));
    final groupIds = {
      for (final element in selected) ?element.groupIds.lastOrNull: true,
    };
    final inGroups = <String>{};
    final members = <String, List<String>>{};
    for (final element in visible) {
      final groupId = element.groupIds.where(groupIds.containsKey).firstOrNull;
      if (groupId == null) continue;
      inGroups.add(element.id);
      members.putIfAbsent(groupId, () => []).add(element.id);
    }
    // One element is not a group.
    for (final MapEntry(key: groupId, value: ids) in members.entries) {
      if (ids.length < 2) groupIds[groupId] = false;
    }
    return Selection(keep({...ids, ...inGroups}), groupIds);
  }

  List<String> get selectedGroups => [
    for (final MapEntry(:key, :value) in _groupIds.entries)
      if (value) key,
  ];

  bool hasGroup(String groupId) => _groupIds[groupId] ?? false;

  /// `selectGroup`: selects a whole group and nothing else as a group.
  Selection withGroup(String groupId, List<Element> visible) {
    final members = elementsInGroup(visible, groupId);
    if (members.length < 2) return Selection(elementIds);
    return Selection(
      {...elementIds, for (final element in members) element.id},
      {groupId: true},
    );
  }
}

/// The selected ones of [elements], in their order.
List<Element> selectedElements(List<Element> elements, Set<String> ids) => [
  for (final element in elements)
    if (ids.contains(element.id)) element,
];

List<Element> elementsInGroup(List<Element> elements, String groupId) => [
  for (final element in elements)
    if (element.groupIds.contains(groupId)) element,
];

/// The elements that are completely in the box.
List<Element> elementsInBox(List<Element> elements, Element box) {
  final outer = coordsOf(box);
  return elements.where((element) {
    final inner = boundsOf(element);
    return outer.minX <= inner.minX &&
        outer.minY <= inner.minY &&
        outer.maxX >= inner.maxX &&
        outer.maxY >= inner.maxY;
  }).toList();
}
