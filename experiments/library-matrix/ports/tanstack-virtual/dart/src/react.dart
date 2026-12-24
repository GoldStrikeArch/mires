// The React 19 bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
import 'dart:js_interop';

import 'page.dart';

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
  external Hook<JSNumber> useReducer(JSFunction reducer, int initial);
  external Hook<JSAny> useState(JSFunction initial);
  external Ref<T> useRef<T extends JSAny?>(T initial);
  external void useLayoutEffect(JSFunction effect, [JSArray<JSAny?> deps]);
}

/// The pair a state hook returns.
extension type Hook<T extends JSAny?>(JSObject _) implements JSObject {
  @JS('0')
  external T get state;
  @JS('1')
  external Setter get set;
}

extension type Setter(JSFunction _) implements JSFunction {
  @JS('call')
  external void signal();
  @JS('call')
  external void update(JSAny? self, JSFunction change);
}

extension type Ref<T extends JSAny?>(JSObject _) implements JSObject {
  external T get current;
}

extension type JsxRuntime(JSObject _) implements JSObject {
  external JSObject jsx(JSAny kind, JSObject props, [JSAny? key]);
  external JSObject jsxs(JSAny kind, JSObject props);
}

extension type ReactDom(JSObject _) implements JSObject {
  external void flushSync(JSFunction f);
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
