// The React 19 bindings the port uses. The builder's facade provides React as
// globalThis.__matrixReact while the program starts.
import 'dart:js_interop';

import 'dom.dart';

@JS('__matrixReact.React')
external _React get _global;
@JS('__matrixReact.JsxRuntime')
external _JsxRuntime get _globalRuntime;
@JS('__matrixReact.ReactDOM')
external _ReactDom get _globalDom;
@JS('__matrixReact.ReactDOMClient')
external _ReactDomClient get _globalClient;

// Read while main() runs: the facade deletes the global afterwards.
late final _React _react;
late final _JsxRuntime _runtime;
late final _ReactDom _reactDom;
late final _ReactDomClient _client;

void loadReact() {
  _react = _global;
  _runtime = _globalRuntime;
  _reactDom = _globalDom;
  _client = _globalClient;
}

/// A Dart object that passes through React. In dart2js the reference is the object itself, so it
/// keeps its identity and costs no wrapper.
typedef Ref<T extends Object?> = ExternalDartReference<T>;

extension type _React(JSObject _) implements JSObject {
  @JS('Children')
  external _Children get children;
  external Element cloneElement(Element element, JSObject props);
  external NodeRef createRef();
  external bool isValidElement(JSAny? value);
  external JSObject memo(JSFunction component, JSFunction isSame);
  external Ref<T> useCallback<T extends Object?>(Ref<T> f, Ref<List<Object?>> deps);
  external void useEffect(JSFunction effect, Ref<List<Object?>> deps);
  external void useLayoutEffect(JSFunction effect, [Ref<List<Object?>> deps]);
  external Ref<T> useMemo<T extends Object?>(JSFunction compute, Ref<List<Object?>> deps);
  external RefObject<T> useRef<T extends Object?>(Ref<T> initial);
  @JS('useRef')
  external NodeRef useNodeRef(JSAny? initial);
  external _StateHook<T> useState<T extends Object?>(JSFunction initial);
}

extension type _Children(JSObject _) implements JSObject {
  external void forEach(JSAny? children, JSFunction visit);
  external JSAny? map(JSAny? children, JSFunction convert);
  external Element only(JSAny? child);
  external JSArray<JSAny?> toArray(JSAny? children);
}

extension type _StateHook<T extends Object?>(JSObject _) implements JSObject {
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

extension type RefObject<T extends Object?>(JSObject _) implements JSObject {
  @JS('current')
  external Ref<T> _current;
  T get current => _current.toDartObject;
  set current(T value) => _current = value.toExternalReference;
}

/// The ref of a DOM element.
extension type NodeRef(JSObject _) implements JSObject {
  external Node? get current;
}

/// A cleanup function may be returned from the effects that have one.
typedef Cleanup = void Function();

void useEffect(void Function() effect, List<Object?> deps) => _react.useEffect(effect.toJS, deps.toExternalReference);
void useLayoutEffect(void Function() effect, [List<Object?>? deps]) =>
    deps == null ? _react.useLayoutEffect(effect.toJS) : _react.useLayoutEffect(effect.toJS, deps.toExternalReference);
void useCleanup(Cleanup cleanup) =>
    _react.useEffect((() => cleanup.toJS).toJS, const <Object?>[].toExternalReference);
void useMount(void Function() mount, Cleanup unmount) => _react.useLayoutEffect(
    (() {
      mount();
      return unmount.toJS;
    }).toJS,
    const <Object?>[].toExternalReference);

T useCallback<T extends Object?>(T f, List<Object?> deps) =>
    _react.useCallback(f.toExternalReference, deps.toExternalReference).toDartObject;
T useMemo<T extends Object?>(T Function() compute, List<Object?> deps) =>
    _react.useMemo<T>((() => compute().toExternalReference).toJS, deps.toExternalReference).toDartObject;
RefObject<T> useRef<T extends Object?>(T initial) => _react.useRef(initial.toExternalReference);
NodeRef useNodeRef() => _react.useNodeRef(null);

/// A ref that holds the value of the latest render.
RefObject<T> useLatest<T extends Object?>(T value) => useRef(value)..current = value;

(T, SetState<T>) useState<T extends Object?>(T Function() initial) {
  final hook = _react.useState<T>((() => initial().toExternalReference).toJS);
  return (hook.state.toDartObject, hook.setState);
}

Element cloneElement(Element element, JSObject props) => _react.cloneElement(element, props);
NodeRef createRef() => _react.createRef();
Element onlyChild(JSAny? child) => _react.children.only(child);
List<JSAny?> childList(JSAny? children) => _react.children.toArray(children).toDart;

/// The children that are elements; the others become null.
JSAny? mapElements(JSAny? children, Element? Function(Element element) convert) => _react.children.map(
    children, ((JSAny? child) => _react.isValidElement(child) ? convert(child as Element) : null).toJS);
void forEachElement(JSAny? children, void Function(Element element) visit) => _react.children.forEach(
    children,
    ((JSAny? child) {
      if (_react.isValidElement(child)) visit(child as Element);
    }).toJS);

/// What React accepts as the type of an element.
typedef Component = JSObject;

/// Props that are one Dart object, and the handlers an enclosing DraggableCore adds to them.
extension type Boxed<T extends Object?>._(JSObject _) implements JSObject {
  external factory Boxed._of({Ref<T> value});
  factory Boxed(T value) => Boxed._of(value: value.toExternalReference);
  @JS('value')
  external Ref<T> get _value;
  T get value => _value.toDartObject;
  external JSFunction? get onMouseDown;
  external JSFunction? get onMouseUp;
}

Component component<T extends Object?>(Element? Function(T props) render) =>
    ((Boxed<T> props) => render(props.value)).toJS;
Component memo<T extends Object?>(Element? Function(T props) render, bool Function(T a, T b) isSame) =>
    _react.memo(component(render) as JSFunction, ((Boxed<T> a, Boxed<T> b) => isSame(a.value, b.value)).toJS);

extension type Element(JSObject _) implements JSObject {
  external String? get key;
  external ChildProps get props;
}

extension type _JsxRuntime(JSObject _) implements JSObject {
  @JS('Fragment')
  external JSAny get fragment;
  external Element jsx(JSAny type, JSObject props, [JSAny? key]);
  external Element jsxs(JSAny type, JSObject props);
}

/// jsx() without a key must not receive one, so the call has two arguments.
Element jsx(JSAny type, JSObject props, {String? key}) =>
    key == null ? _runtime.jsx(type, props) : _runtime.jsx(type, props, key.toJS);
Element jsxs(JSAny type, JSObject props) => _runtime.jsxs(type, props);
Element fragment(List<Element> children) => _runtime.jsxs(_runtime.fragment, Html(children: children.toJS));

extension type _ReactDom(JSObject _) implements JSObject {
  external void flushSync(JSFunction f);
}

void flushSync(void Function() f) => _reactDom.flushSync(f.toJS);

extension type _ReactDomClient(JSObject _) implements JSObject {
  external Root createRoot(Node host);
}

extension type Root(JSObject _) implements JSObject {
  external void render(Element element);
  external void unmount();
}

Root createRoot(Node host) => _client.createRoot(host);
