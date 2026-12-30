/// The React 19 bindings the port uses. The builder's facade provides React as
/// globalThis.__matrixReact while the program starts.
library;

import 'dart:js_interop';

import 'page.dart' show Element;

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
typedef _Opaque<T extends Object?> = ExternalDartReference<T>;

typedef _Deps = _Opaque<List<Object?>>;

/// What a component renders: an element, a text, a list or nothing.
typedef Node = JSAny?;

/// A function that undoes an effect.
typedef Cleanup = void Function();

extension type _React(JSObject _) implements JSObject {
  external String useId();
  external Ref<T> useRef<T extends Object?>(_Opaque<T> initial);
  @JS('useRef')
  external ElementRef useElementRef(JSAny? initial);
  external _StateHook<T> useState<T extends Object?>(JSFunction initial);
  external _Opaque<T> useMemo<T extends Object?>(JSFunction compute, _Deps deps);
  external void useEffect(JSFunction effect, _Deps deps);
  external void useLayoutEffect(JSFunction effect, [_Deps deps]);
  external _Opaque<T> useSyncExternalStore<T extends Object?>(
    JSFunction subscribe,
    JSFunction snapshot,
    JSFunction serverSnapshot,
  );
  external Context<T> createContext<T extends Object>();
  external _Opaque<T>? useContext<T extends Object>(Context<T> context);
}

String useId() => _react.useId();

/// A mutable place that lasts as long as its component.
extension type Ref<T extends Object?>(JSObject _) implements JSObject {
  @JS('current')
  external _Opaque<T> _current;
  T get current => _current.toDartObject;
  set current(T value) => _current = value.toExternalReference;
}

Ref<T> useRef<T extends Object?>(T initial) => _react.useRef(initial.toExternalReference);

/// The ref of a DOM element.
extension type ElementRef(JSObject _) implements JSObject {
  external Element? current;
}

ElementRef useElementRef() => _react.useElementRef(null);

extension type _StateHook<T extends Object?>(JSObject _) implements JSObject {
  @JS('0')
  external _Opaque<T> get state;
  @JS('1')
  external SetState<T> get setState;
}

extension type SetState<T extends Object?>(JSFunction _) implements JSFunction {
  void call(T Function(T current) update) =>
      callAsFunction(null, ((_Opaque<T> current) => update(current.toDartObject).toExternalReference).toJS);
}

(T, SetState<T>) useState<T extends Object?>(T Function() initial) {
  final hook = _react.useState<T>((() => initial().toExternalReference).toJS);
  return (hook.state.toDartObject, hook.setState);
}

T useMemo<T extends Object?>(T Function() compute, List<Object?> deps) =>
    _react.useMemo<T>((() => compute().toExternalReference).toJS, deps.toExternalReference).toDartObject;

@JS('undefined')
external JSAny? get _undefined;

/// An effect without a cleanup must return `undefined`: React would call `null`.
JSFunction _effect(Cleanup? Function() effect) => (() => effect()?.toJS ?? _undefined).toJS;

void useEffect(Cleanup? Function() effect, List<Object?> deps) =>
    _react.useEffect(_effect(effect), deps.toExternalReference);

/// Without [deps] the effect runs after every render.
void useLayoutEffect(Cleanup? Function() effect, [List<Object?>? deps]) => deps == null
    ? _react.useLayoutEffect(_effect(effect))
    : _react.useLayoutEffect(_effect(effect), deps.toExternalReference);

T useSyncExternalStore<T extends Object?>(JSFunction subscribe, T Function() snapshot) {
  final getSnapshot = (() => snapshot().toExternalReference).toJS;
  return _react.useSyncExternalStore<T>(subscribe, getSnapshot, getSnapshot).toDartObject;
}

extension type Context<T extends Object>(JSObject _) implements JSObject {
  @JS('Provider')
  external JSObject get _provider;
  Node provide(T value, Node children) =>
      jsx(_provider, _ProviderProps(value: value.toExternalReference, children: children));
}

extension type _ProviderProps._(JSObject _) implements JSObject {
  external factory _ProviderProps({_Opaque<Object> value, Node children});
}

/// A context without a default value.
Context<T> createContext<T extends Object>() => _react.createContext();

T? useContext<T extends Object>(Context<T> context) => _react.useContext(context)?.toDartObject;

/// Props that are one Dart object.
extension type _Boxed<T extends Object?>._(JSObject _) implements JSObject {
  external factory _Boxed({_Opaque<T> value});
  external _Opaque<T> get value;
}

/// A component whose props are a [T]. A call makes an element of it.
extension type Component<T extends Object?>._(JSFunction _) implements JSFunction {
  Component(Node Function(T props) render) : _ = ((_Boxed<T> props) => render(props.value.toDartObject)).toJS;
  Node call(T props, {String? key}) => jsx(this, _Boxed(value: props.toExternalReference), key: key);
}

extension type _JsxRuntime(JSObject _) implements JSObject {
  @JS('Fragment')
  external JSAny get fragment;
  external JSObject jsx(JSAny type, JSObject props, [JSAny? key]);
  external JSObject jsxs(JSAny type, JSObject props);
}

/// jsx() without a key must not receive one, so the call has two arguments.
Node jsx(JSAny type, JSObject props, {String? key}) =>
    key == null ? _runtime.jsx(type, props) : _runtime.jsx(type, props, key.toJS);

Node jsxs(JSAny type, JSObject props) => _runtime.jsxs(type, props);
JSAny get fragmentType => _runtime.fragment;
Node text(String text) => text.toJS;

/// The text of a child that is text.
String? textOf(Node child) => child.isA<JSString>() ? (child as JSString).toDart : null;

extension type _ReactDom(JSObject _) implements JSObject {
  external void flushSync(JSFunction action);
}

void flushSync(void Function() action) => _reactDom.flushSync(action.toJS);

extension type _ReactDomClient(JSObject _) implements JSObject {
  external Root createRoot(Element host);
}

extension type Root(JSObject _) implements JSObject {
  external void render(Node node);
  external void unmount();
}

Root createRoot(Element host) => _client.createRoot(host);
