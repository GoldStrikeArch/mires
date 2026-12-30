// The DOM bindings the port uses, and the props of host elements.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'model.dart';
import 'react.dart';

typedef Listener = void Function(DomEvent event);

extension type EventTarget(JSObject _) implements JSObject {
  external void addEventListener(String type, JSFunction listener, bool capture);
  external void removeEventListener(String type, JSFunction listener, bool capture);
  external bool dispatchEvent(JSObject event);
}

extension type Node(JSObject _) implements EventTarget {
  external String get innerHTML;
  external NodeList get children;
  external Node get firstElementChild;
  external Node get lastElementChild;
  external Node? get parentElement;
  external Node? get offsetParent;
  external InlineStyle get style;
  external double get clientHeight;
  external double get clientWidth;
  external double get clientLeft;
  external double get clientTop;
  external double get scrollHeight;
  external double get scrollWidth;
  external double scrollLeft;
  external double scrollTop;
  external void appendChild(Node node);
  external void remove();
  external bool matches(String selector);
  external NodeList querySelectorAll(String selector);
  external DomRect getBoundingClientRect();
}

extension type NodeList(JSObject _) implements JSObject {
  external int get length;
  external Node item(int index);
}

extension type InlineStyle(JSObject _) implements JSObject {
  external String cssText;
  external String get height;
}

extension type DomRect(JSObject _) implements JSObject {
  external double get left;
  external double get top;
  external double get right;
  external double get bottom;
  external double get width;
  external double get height;
}

/// A mouse or keyboard event, native or React's own.
extension type DomEvent(JSObject _) implements JSObject {
  external Node get target;
  external Node get currentTarget;
  external DomEvent? get nativeEvent;
  external String get type;
  external int get button;
  external double get clientX;
  external double get clientY;
  external String get key;
  external bool get ctrlKey;
  external bool get metaKey;
  external bool get altKey;
  external bool get defaultPrevented;
  external void preventDefault();
  external void stopPropagation();
}

extension type EventInit._(JSObject _) implements JSObject {
  external factory EventInit.mouse({bool bubbles, bool cancelable, int button, double clientX, double clientY});
  external factory EventInit.key({bool bubbles, bool cancelable, String key});
}

@JS()
extension type MouseEvent._(JSObject _) implements JSObject {
  external factory MouseEvent(String type, EventInit init);
}

@JS()
extension type KeyboardEvent._(JSObject _) implements JSObject {
  external factory KeyboardEvent(String type, EventInit init);
}

@JS()
external Document get document;

extension type Document(JSObject _) implements EventTarget {
  external Node get body;
  external Node createElement(String tag);
}

extension type ComputedStyle(JSObject _) implements JSObject {
  external String get overflowX;
  external String get overflowY;
  external String get direction;
}

@JS()
external ComputedStyle getComputedStyle(Node element);
@JS()
external int requestAnimationFrame(JSFunction callback);
@JS()
external void cancelAnimationFrame(int frame);

/// Inline styles: a constructor per set of properties, which React applies in their order.
extension type Style._(JSObject _) implements JSObject {
  external factory Style.transform({
    String transform,
    @JS('WebkitTransform') String webkitTransform,
    @JS('MozTransform') String mozTransform,
    String msTransform,
    @JS('OTransform') String oTransform,
    String width,
    String height,
    String position,
  });
  external factory Style.topLeft({String top, String left, String width, String height, String position});
  external factory Style.container({String position, String height});
  external factory Style.height({String height});
  external factory Style.tile({String backgroundColor});

  /// The properties of [styles], where later ones win.
  static Style merged(List<Style?> styles) {
    final target = JSObject();
    for (final style in styles) {
      _assign(target, style);
    }
    return target as Style;
  }

  Iterable<(String, JSAny?)> get entries => _keys(this).toDart.map((name) => (name.toDart, this[name.toDart]));
}

@JS('Object.assign')
external void _assign(JSObject target, JSObject? source);
@JS('Object.keys')
external JSArray<JSString> _keys(JSObject object);

/// What the grid reads from a child.
extension type ChildProps(JSObject _) implements JSObject {
  external String? get className;
  external Style? get style;
  external JSAny? get children;
  @JS('data-grid')
  external DataGrid? get dataGrid;
}

/// The `data-grid` prop of a child: a plain object, as an application would write it.
extension type DataGrid._(JSObject _) implements JSObject {
  external factory DataGrid({double x, double y, double w, double h, double minW, double maxW, double maxH});
  external double get x;
  external double get y;
  external double get w;
  external double get h;
  external double? get minW;
  external double? get maxW;
  external double? get minH;
  external double? get maxH;
  Limits get limits => (minW: minW, maxW: maxW, minH: minH, maxH: maxH);
}

/// Props of a host element. A call compiles to an object literal with the properties it names, in
/// the order of the declaration.
extension type Html._(JSObject _) implements JSObject {
  external factory Html({
    String dir,
    NodeRef ref,
    String className,
    Style style,
    @JS('data-grid') DataGrid? dataGrid,
    JSFunction? onMouseDown,
    JSFunction? onMouseUp,
    JSAny? children,
  });
  external factory Html.slider({
    NodeRef ref,
    String className,
    int tabIndex,
    String role,
    @JS('aria-label') String ariaLabel,
    @JS('aria-orientation') String? ariaOrientation,
    @JS('aria-valuemin') double ariaValueMin,
    @JS('aria-valuemax') double? ariaValueMax,
    @JS('aria-valuenow') double ariaValueNow,
    @JS('aria-valuetext') String ariaValueText,
    JSFunction onKeyDown,
  });
}

/// The names that are not empty.
String classes(List<String?> names) => names.nonNulls.where((name) => name.isNotEmpty).join(' ');
