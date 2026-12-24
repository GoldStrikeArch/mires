// The React 19 and DOM bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

@JS('__matrixReact.React')
external React get _react;
@JS('__matrixReact.JsxRuntime')
external JsxRuntime get _runtime;
@JS('__matrixReact.ReactDOM')
external ReactDom get _reactDom;
@JS('__matrixReact.ReactDOMClient')
external ReactDomClient get _client;

// Read while main() runs: the facade deletes the global afterwards.
late final React react;
late final JsxRuntime runtime;
late final ReactDom reactDom;
late final ReactDomClient client;

void loadReact() {
  react = _react;
  runtime = _runtime;
  reactDom = _reactDom;
  client = _client;
}

extension type React(JSObject _) implements JSObject {
  /// A memo component is an object, not a function.
  external JSObject memo(JSFunction component);
  external JSArray<JSAny?> useState(JSAny? initial);
  external JSFunction useCallback(JSFunction f, JSArray<JSAny?> deps);
  external Ref useRef(JSAny? initial);
  external void useEffect(JSFunction effect, JSArray<JSAny?> deps);
}

extension type Ref(JSObject _) implements JSObject {
  external Node? get current;
}

extension type JsxRuntime(JSObject _) implements JSObject {
  external JSObject jsx(JSAny kind, JSObject props, [JSAny? key]);
  external JSObject jsxs(JSAny kind, JSObject props);
}

extension type ReactDom(JSObject _) implements JSObject {
  @JS('flushSync')
  external void _flushSync(JSFunction f);
  void flushSync(void Function() f) => _flushSync(f.toJS);
}

extension type ReactDomClient(JSObject _) implements JSObject {
  external Root createRoot(Node host);
}

extension type Root(JSObject _) implements JSObject {
  external void render(JSObject element);
  external void unmount();
}

/// jsx() without a key must not receive one, so the call has two arguments.
JSObject jsx(JSAny kind, JSObject props) => runtime.jsx(kind, props);
JSObject jsxKeyed(JSAny kind, JSObject props, int key) => runtime.jsx(kind, props, key.toJS);
JSObject jsxs(JSAny kind, JSObject props) => runtime.jsxs(kind, props);

@JS()
external Document get document;

extension type Document(JSObject _) implements JSObject {
  external Node get body;
  external Node createElement(String tag);
}

extension type Node(JSObject _) implements JSObject {
  external set title(String value);
  external String get innerHTML;
  external String get textContent;
  external void appendChild(Node node);
  external void remove();
  external void click();
  external Node querySelector(String selector);
  external NodeList querySelectorAll(String selector);
}

extension type NodeList(JSObject _) implements JSObject {
  external int get length;
  external Node item(int index);
}
