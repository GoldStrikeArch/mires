/// What the driver uses of the page, beyond the renderer's own bindings.
library;

import 'dart:js_interop';

import 'dom.dart';

extension type PageNode._(DomNode _) implements DomNode {
  external PageNodes get children;
  external PageNodes get childNodes;
  external PageNode get firstChild;
  external String get nodeName;
  external bool get isConnected;
  external String get textContent;
  external String get innerHTML;
  external void appendChild(DomNode node);
  external PageNode querySelector(String selector);
  external PageNodes querySelectorAll(String selector);
  external void click();
  external bool dispatchEvent(DomEvent event);
}

extension type PageNodes._(JSObject _) implements JSObject {
  external int get length;
  external PageNode item(int index);
}

extension type MutationRecord._(JSObject _) implements JSObject {
  external String get type;
  external PageNode get target;
  external PageNodes get addedNodes;
  external PageNodes get removedNodes;
  external String get attributeName;
}

extension type ObserverInit._(JSObject _) implements JSObject {
  external factory ObserverInit({bool attributes, bool characterData, bool childList, bool subtree});
}

extension type MutationObserver._(JSObject _) implements JSObject {
  external factory MutationObserver(JSFunction callback);
  external void observe(DomNode node, ObserverInit init);
  external JSArray<MutationRecord> takeRecords();
  external void disconnect();
}
