/// The DOM as the port sees it.
library;

import 'dart:js_interop';

extension type Style._(JSObject _) implements JSObject {
  external set cssText(String value);
  external void setProperty(String name, String value);
}

extension type ScrollOptions._(JSObject _) implements JSObject {
  external factory ScrollOptions({String block});
}

extension type NodeList._(JSObject _) implements JSObject {
  external int get length;
  external Element item(int index);
}

extension type Element._(JSObject _) implements JSObject {
  external void appendChild(Element child);
  external void remove();
  external Element? querySelector(String selector);
  external NodeList querySelectorAll(String selector);
  external Element? closest(String selector);
  external bool matches(String selector);
  external Element? get parentElement;
  external Element? get firstChild;
  external Element? get nextElementSibling;
  external Element? get previousElementSibling;
  external String? getAttribute(String name);
  external void setAttribute(String name, String value);
  external bool hasAttribute(String name);
  external String get id;
  external bool get hidden;
  external String get textContent;
  external String get innerHTML;
  external int get offsetHeight;
  external double get scrollTop;
  external Style get style;
  external void focus();
  external void scrollIntoView(ScrollOptions options);
  external String get value;
  external void setRangeText(String text, int start, int end, String mode);
  external void addEventListener(String type, JSFunction listener);
  external void removeEventListener(String type, JSFunction listener);
  external bool dispatchEvent(Event event);

  List<Element> queryAll(String selector) {
    final nodes = querySelectorAll(selector);
    return [for (var i = 0; i < nodes.length; i++) nodes.item(i)];
  }

  void scrollToNearest() => scrollIntoView(ScrollOptions(block: 'nearest'));
}

extension type Document._(JSObject _) implements JSObject {
  external Element get body;
  external Element? get activeElement;
  external Element createElement(String name);
  external Element? getElementById(String id);
}

@JS()
external Document get document;

@JS()
external String encodeURIComponent(String text);

@JS()
external int requestAnimationFrame(JSFunction callback);

@JS()
external void cancelAnimationFrame(int frame);

extension type ResizeObserver._(JSObject _) implements JSObject {
  external factory ResizeObserver(JSFunction callback);
  external void observe(Element element);
  external void unobserve(Element element);
}

extension type EventInit._(JSObject _) implements JSObject {
  external factory EventInit({bool bubbles, bool cancelable});
}

extension type KeyInit._(JSObject _) implements EventInit {
  external factory KeyInit({
    bool bubbles,
    bool cancelable,
    String key,
    bool ctrlKey,
    bool altKey,
    bool metaKey,
    bool isComposing,
  });
}

extension type Event._(JSObject _) implements JSObject {
  external factory Event(String type, EventInit init);
}

extension type MouseEvent._(JSObject _) implements Event {
  external factory MouseEvent(String type, EventInit init);
}

extension type PointerEvent._(JSObject _) implements Event {
  external factory PointerEvent(String type, EventInit init);
}

extension type KeyboardEvent._(JSObject _) implements Event {
  external factory KeyboardEvent(String type, KeyInit init);
  external bool get isComposing;
}

/// React's keyboard event.
extension type KeyEvent._(JSObject _) implements JSObject {
  external String get key;
  external int get keyCode;
  external bool get ctrlKey;
  external bool get altKey;
  external bool get metaKey;
  external bool get defaultPrevented;
  external KeyboardEvent get nativeEvent;
  external void preventDefault();
}

extension type ChangeEvent._(JSObject _) implements JSObject {
  external Element get target;
}
