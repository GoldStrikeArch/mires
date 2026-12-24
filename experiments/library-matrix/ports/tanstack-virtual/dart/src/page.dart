// The browser API the virtualizer and the driver use.
import 'dart:js_interop';

@JS()
external Document get document;

extension type Document(JSObject _) implements JSObject {
  external Node get body;
  external Node createElement(String tag);
  external Window get defaultView;
}

extension type Window(JSObject _) implements JSObject {
  external int setTimeout(JSFunction callback, int delay);
  external void clearTimeout([int timer]);
}

extension type Node(JSObject _) implements JSObject {
  external Document get ownerDocument;
  external String get innerHTML;
  external void appendChild(Node node);
  external void remove();
  external void click();
  external Node querySelector(String selector);
  external double get clientWidth;
  external double get clientHeight;
  external double get scrollHeight;
  external double get scrollTop;
  external set scrollTop(double top);
  external void scrollTo(ScrollOptions options);
  external void dispatchEvent(Event event);
  external void addEventListener(String type, JSFunction listener, ListenerOptions options);
  external void removeEventListener(String type, JSFunction listener, [ListenerOptions options]);
}

extension type ScrollOptions._(JSObject _) implements JSObject {
  external factory ScrollOptions({double top});
}

extension type ListenerOptions._(JSObject _) implements JSObject {
  external factory ListenerOptions({bool passive});
  external factory ListenerOptions.capture({bool capture, bool passive});
}

@JS()
extension type Event._(JSObject _) implements JSObject {
  external factory Event(String type);
}

extension type ObserveOptions._(JSObject _) implements JSObject {
  external factory ObserveOptions({String box});
}

@JS()
extension type ResizeObserver._(JSObject _) implements JSObject {
  external factory ResizeObserver(JSFunction callback);
  external void observe(Node target, ObserveOptions options);
  external void unobserve(Node target);
}
