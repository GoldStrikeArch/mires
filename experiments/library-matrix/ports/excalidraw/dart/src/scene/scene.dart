// element/Scene.ts: the elements in their z-order, deleted ones included, and
// the maps over them.

import '../element/element.dart';
import '../element/seeded_random.dart';
import '../element/update.dart';
import 'order.dart';

final class Scene {
  List<Element> _elements = const [];
  ElementMap _byId = {};
  List<Element> _visible = const [];
  // ignore: unused_field, the package keeps this map too
  ElementMap _visibleById = {};

  // ignore: unused_field, a new number after every change
  int _nonce = 0;

  Scene(List<Element> elements) {
    replaceAll(elements);
  }

  /// All elements, deleted ones included.
  List<Element> get elements => _elements;
  ElementMap get byId => _byId;

  /// The elements that are not deleted.
  List<Element> get visible => _visible;

  void triggerUpdate() => _nonce = nextNonce();

  void replaceAll(List<Element> next) {
    syncInvalidIndices(next);
    _elements = next;
    _byId = toMap(next);
    _visible = [
      for (final element in next)
        if (!element.isDeleted) element,
    ];
    _visibleById = toMap(_visible);
    triggerUpdate();
  }

  void insertAt(Element element, int position) {
    final next = [
      ..._elements.take(position),
      element,
      ..._elements.skip(position),
    ];
    syncMovedIndices(next, toMap([element]));
    replaceAll(next);
  }

  void insert(Element element) => insertAt(element, _elements.length);

  int positionOf(String id) =>
      _elements.indexWhere((element) => element.id == id);

  void mutate(Element element, Update update) {
    final version = element.version;
    element.mutate(update);
    if (_byId.containsKey(element.id) && element.version != version) {
      triggerUpdate();
    }
  }
}
