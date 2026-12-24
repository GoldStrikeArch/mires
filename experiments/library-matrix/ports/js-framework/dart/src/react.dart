// The React 19 and DOM bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
import 'dart:js_interop';

import 'store.dart';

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

// Dart objects that pass through React. In dart2js an external reference is the object itself, so
// it keeps its identity and costs no wrapper.
typedef RowRef = ExternalDartReference<RowData>;
typedef StateRef = ExternalDartReference<TableState>;
typedef ActionRef = ExternalDartReference<TableAction>;

extension type React(JSObject _) implements JSObject {
  /// A memo component is an object, not a function.
  external JSObject memo(JSFunction component, JSFunction equal);
  external Reducer useReducer(JSFunction reducer, StateRef initial);
}

extension type Reducer(JSObject _) implements JSObject {
  @JS('0')
  external StateRef get state;
  @JS('1')
  external Dispatch get dispatch;
}

extension type Dispatch(JSFunction _) implements JSFunction {
  @JS('call')
  external void _call(JSAny? self, ActionRef action);
  void send(TableAction action) => _call(null, action.toExternalReference);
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
  external String get innerHTML;
  external String get textContent;
  external int get childElementCount;
  external NodeList get children;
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
