// The React 19 and DOM bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
import 'dart:js_interop';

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

/// A Dart object that passes through React. In dart2js the reference is the object itself, so it
/// keeps its identity and costs no wrapper; a list is a JS array, and a string, number or bool is
/// the JS value.
typedef Ref<T extends Object?> = ExternalDartReference<T>;

extension type React(JSObject _) implements JSObject {
  external Context<T> createContext<T extends Object?>(JSAny? initial);

  /// A memo component is an object, not a function.
  external JSObject memo(JSFunction component);
  external Ref<T> useCallback<T extends Object?>(Ref<T> f, Ref<List<Object?>> deps);
  @JS('useCallback')
  external JSFunction useJSCallback(JSFunction f, Ref<List<Object?>> deps);
  external Ref<T> useContext<T extends Object?>(Context<T> context);
  external void useEffect(JSFunction effect, Ref<List<Object?>> deps);
  external void useLayoutEffect(JSFunction effect, Ref<List<Object?>> deps);
  external Ref<T> useMemo<T extends Object?>(JSFunction compute, Ref<List<Object?>> deps);
  external RefObject<T> useRef<T extends Object?>(Ref<T> initial);
  @JS('useRef')
  external NodeRef useNodeRef(JSAny? initial);
  external StateHook<T> useState<T extends Object?>(Ref<T> initial);
  @JS('useState')
  external StateHook<T> useLazyState<T extends Object?>(JSFunction initial);
  external Ref<T> useSyncExternalStore<T extends Object?>(JSFunction subscribe, JSFunction snapshot, JSFunction server);
}

extension type Context<T extends Object?>(JSObject _) implements JSObject {
  @JS('Provider')
  external JSObject get provider;
}

extension type RefObject<T extends Object?>(JSObject _) implements JSObject {
  external Ref<T> current;
}

extension type NodeRef(JSObject _) implements JSObject {
  external Node? get current;
}

extension type StateHook<T extends Object?>(JSObject _) implements JSObject {
  @JS('0')
  external Ref<T> get state;
  @JS('1')
  external SetState<T> get setState;
}

extension type SetState<T extends Object?>(JSFunction _) implements JSFunction {
  @JS('call')
  external void _call(JSAny? self, JSFunction update);
  void call(T Function(T current) update) =>
      _call(null, ((Ref<T> current) => update(current.toDartObject).toExternalReference).toJS);
}

extension type JsxRuntime(JSObject _) implements JSObject {
  @JS('Fragment')
  external JSAny get fragment;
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
JSObject jsxKeyed(JSAny kind, JSObject props, String key) => runtime.jsx(kind, props, key.toJS);
JSObject jsxs(JSAny kind, JSObject props) => runtime.jsxs(kind, props);

@JS()
external Document get document;

extension type Document(JSObject _) implements JSObject {
  external Node get body;
  external Node createElement(String tag);
}

extension type Node(JSObject _) implements JSObject {
  external String get innerHTML;
  external int get childElementCount;
  external NodeList get children;
  external CssStyle get style;
  external void appendChild(Node node);
  external void remove();
  external String getAttribute(String name);
  external Node querySelector(String selector);
  external bool dispatchEvent(MouseEvent event);
}

extension type NodeList(JSObject _) implements JSObject {
  external Node item(int index);
}

extension type CssStyle(JSObject _) implements JSObject {
  external String transform;
}

extension type MouseEventInit._(JSObject _) implements JSObject {
  external factory MouseEventInit({bool bubbles});
}

@JS()
extension type MouseEvent._(JSObject _) implements JSObject {
  external factory MouseEvent(String type, MouseEventInit init);
}
