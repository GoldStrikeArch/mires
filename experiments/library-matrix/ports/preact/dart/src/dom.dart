/// The browser API of the renderer, and what Preact keeps on its DOM nodes.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'vnode.dart';

@JS('Event')
extension type DomEvent._(JSObject _) implements JSObject {
  external factory DomEvent(String type, [DomEventInit init]);
  external DomNode get target;
  external DomNode get currentTarget;

  /// The logical time at which any listener first saw the event.
  @JS('_dispatched')
  external int? dispatched;
}

extension type DomEventInit._(JSObject _) implements JSObject {
  external factory DomEventInit({bool bubbles});
}

extension type CssStyle._(JSObject _) implements JSObject {
  external set cssText(String value);
  external void setProperty(String name, String value);
}

/// Elements, text nodes and comments behind one type: the renderer asks each for what it has.
extension type DomNode._(JSObject _) implements JSObject {
  external Document? get ownerDocument;
  external String? get namespaceURI;
  external int get nodeType;
  external DomNode? get parentNode;
  external DomNode? get nextSibling;
  external DomNode? get firstChild;
  external CssStyle get style;
  external bool get checked;
  external String value;
  external String data;
  external set title(String value);
  @JS('_preact')
  external ExternalDartReference<ElementState>? _state;
  external void remove();
  external void insertBefore(DomNode node, DomNode? before);
  external void moveBefore(DomNode node, DomNode? before);
  external void setAttribute(String name, JSAny value);
  external void removeAttribute(String name);
  external void addEventListener(String event, JSFunction listener, bool capture);
  external void removeEventListener(String event, JSFunction listener, bool capture);

  ElementState? get state => _state?.toDartObject;

  ElementState get stateOrNew {
    if (state case final state?) return state;
    final created = ElementState();
    _state = created.toExternalReference;
    return created;
  }

  bool get isComment => nodeType == 8;
  bool get canMove => has('moveBefore');
  Namespace get namespace => namespaceURI == Namespace.svg.uri ? .svg : .html;
  Document get _owner => ownerDocument ?? document;
  DomNode createText(String text) => _owner.createTextNode(text);

  /// Creates an element for a child of this node, which doubles as the creation options.
  DomNode createElement(Namespace namespace, String tag) => _owner.createElementNS(namespace.uri, tag, this);

  /// `node[name] = value`; false when the property cannot be written.
  bool assign(String name, JSAny value) {
    try {
      return reflectSet(this, name, value);
    } catch (_) {
      return false;
    }
  }
}

@JS('Reflect.set')
external bool reflectSet(JSObject target, String name, JSAny value);

extension type Document._(JSObject _) implements JSObject {
  external DomNode get body;
  external DomNode createElement(String tag);
  external DomNode createTextNode(String text);
  external DomNode createElementNS(String namespace, String tag, DomNode options);
}

@JS()
external Document get document;

enum Namespace {
  html('http://www.w3.org/1999/xhtml'),
  svg('http://www.w3.org/2000/svg');

  const Namespace(this.uri);
  final String uri;
}

final class Listener {
  Listener(this.name);
  final String name;
  Handler? handler;
  int attached = 0;
}

/// What a callback ref left on its element, until the ref is detached.
final class Attachment {
  Attachment(this.cleanup);
  final Cleanup? cleanup;
}

final class ElementState {
  final List<Listener> listeners = [];
  Attachment? attachment;
}
