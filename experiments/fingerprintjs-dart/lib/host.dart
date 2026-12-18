/// JS interop used by the FingerprintJS port.
///
/// Nothing here reads `window` / `document` / `navigator` / `screen` at
/// library load. Browser globals are only touched from exported functions.
library;

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:web/web.dart' as web;

const algorithmVersion = '5.2.0';

final JSObject _global = globalContext;

@JS('undefined')
external JSAny? get jsUndefined;
JSAny? get jsNull => null;

JSAny? g(String name) => _global.getProperty(name.toJS);

web.Window? get jsWindow => g('window') as web.Window?;
web.Document? get jsDocument => g('document') as web.Document?;
JSAny? get jsNavigator => g('navigator');
JSAny? get jsScreen => g('screen');

JSAny? getp(JSAny? obj, String key) {
  if (obj.isUndefinedOrNull) return jsUndefined;
  return (obj as JSObject).getProperty(key.toJS);
}

void setp(JSAny? obj, String key, JSAny? value) {
  (obj as JSObject).setProperty(key.toJS, value);
}

@JS('Object.prototype.hasOwnProperty.call')
external bool hasOwn(JSAny? obj, String key);

bool hasIn(JSAny? obj, String key) =>
    obj.isDefinedAndNotNull && (obj as JSObject).has(key);

bool isUndef(JSAny? value) => value.isUndefined;

bool isNull(JSAny? value) => value.isNull;

bool isJsNull(JSAny? value) => value.isNull;

bool isUndefOrNull(JSAny? value) => value.isUndefinedOrNull;

bool isFunction(JSAny? value) => value.typeofEquals('function');

bool isObject(JSAny? value) =>
    value.typeofEquals('object') && value.isDefinedAndNotNull;

bool isPromise(JSAny? value) =>
    (isObject(value) || isFunction(value)) && isFunction(getp(value, 'then'));

@JS('Array.isArray')
external bool isArray(JSAny? value);

bool instanceOf(JSAny? value, JSAny? ctor) =>
    isFunction(ctor) && value.instanceof(ctor as JSFunction);

bool isError(JSAny? value) => instanceOf(value, g('Error'));

JSObject jsObject() => JSObject();

JSArray<JSAny?> jsArray([Iterable<JSAny?> items = const []]) =>
    items.toList().toJS;

JSAny? call2(JSAny? fn, JSAny? a, JSAny? b) =>
    (fn as JSFunction).callAsFunction(jsUndefined, a, b);

void resolve1(JSAny? resolve, JSAny? value) {
  (resolve as JSFunction).callAsFunction(jsUndefined, value);
}

int jsLength(JSAny? value) {
  final len = getp(value, 'length');
  if (len == null || isUndef(len)) return 0;
  return (len as JSNumber).toDartInt;
}

JSAny? jsIndex(JSAny? value, int index) {
  if (value.isUndefinedOrNull) return jsUndefined;
  return (value as JSObject).getProperty(index.toJS);
}

void jsSetIndex(JSAny? value, int index, JSAny? item) {
  (value as JSObject).setProperty(index.toJS, item);
}

void jsPush(JSAny? array, JSAny? item) {
  (array as JSObject).callMethodVarArgs('push'.toJS, [item]);
}

JSAny? jsCall(JSAny? fn, JSAny? thisArg, [List<JSAny?> args = const []]) {
  return (fn as JSFunction).callMethodVarArgs('apply'.toJS, [
    thisArg,
    jsArray(args),
  ]);
}

(bool, JSAny?) tryCall(
  JSAny? fn,
  JSAny? thisArg, [
  List<JSAny?> args = const [],
]) {
  final result = _tryApply(fn, thisArg, jsArray(args));
  return ((result[0] as JSBoolean).toDart, result[1]);
}

// Keep exceptions thrown by user sources intact across dart2js error wrapping.
late final JSObject _interop;

void initializeBindings() {
  _interop = g('__fp_dart_exports') as JSObject;
}

JSArray<JSAny?> _tryApply(JSAny? fn, JSAny? receiver, JSArray<JSAny?> args) =>
    _interop.callMethodVarArgs('tryApply'.toJS, [fn, receiver, args]);

(bool, JSAny?) tryHost(JSAny? Function() action) {
  try {
    return (true, action());
  } catch (error) {
    return (false, asJsError(error));
  }
}

JSAny? asJsError(Object error) {
  if (error is! Error && error is! Exception) return error as JSAny;
  return makeError('Error', error.toString());
}

@JS('Object.defineProperty')
external void _defineProperty(JSObject target, String key, JSObject descriptor);

JSFunction namedFun(String name, int arity, JSFunction callback) {
  // dart2js dispatches on arguments.length. Every adapter takes four slots,
  // including the undefined slots for arguments omitted by JavaScript callers.
  final impl = _interop.callMethod<JSFunction>('adapt'.toJS, callback);
  _defineProperty(
    impl,
    'name',
    _DataProperty(value: name.toJS, configurable: true),
  );
  _defineProperty(
    impl,
    'length',
    _DataProperty(value: arity.toJS, configurable: true),
  );
  return impl;
}

extension type _DataProperty._(JSObject _) implements JSObject {
  external factory _DataProperty({
    required JSAny? value,
    required bool configurable,
  });
}

JSFunction dartFun0(String name, JSAny? Function() impl, {int arity = 0}) {
  return namedFun(
    name,
    arity,
    ((JSAny? a, JSAny? b, JSAny? c, JSAny? d) {
      return impl();
    }).toJS,
  );
}

JSFunction dartFun1(
  String name,
  JSAny? Function(JSAny?) impl, {
  int arity = 1,
}) {
  return namedFun(
    name,
    arity,
    ((JSAny? a, JSAny? b, JSAny? c, JSAny? d) {
      return impl(a);
    }).toJS,
  );
}

JSFunction dartFun2(
  String name,
  JSAny? Function(JSAny?, JSAny?) impl, {
  int arity = 2,
}) {
  return namedFun(
    name,
    arity,
    ((JSAny? a, JSAny? b, JSAny? c, JSAny? d) {
      return impl(a, b);
    }).toJS,
  );
}

JSFunction dartFun4(
  String name,
  JSAny? Function(JSAny?, JSAny?, JSAny?, JSAny?) impl, {
  int arity = 4,
}) {
  return namedFun(
    name,
    arity,
    ((JSAny? a, JSAny? b, JSAny? c, JSAny? d) {
      return impl(a, b, c, d);
    }).toJS,
  );
}

@JS('JSON.stringify')
external JSAny? jsonStringify(JSAny? value, [JSAny? replacer, JSAny? space]);

@JS('Object.keys')
external JSArray<JSAny?> objectKeys(JSAny? value);

@JS('Date.now')
external double dateNow();

@JS('parseInt')
external double jsParseInt(JSAny? value);

@JS('parseFloat')
external double jsParseFloat(JSAny? value);

@JS('Number.isNaN')
external bool jsIsNaN(JSAny? value);

@JS('Number.isFinite')
external bool jsIsFinite(JSAny? value);

JSAny? jsNew0(JSAny? ctor) => (ctor as JSFunction).callAsConstructor();
JSAny? jsNew1(JSAny? ctor, JSAny? a) =>
    (ctor as JSFunction).callAsConstructor(a);
JSAny? jsNew2(JSAny? ctor, JSAny? a, JSAny? b) =>
    (ctor as JSFunction).callAsConstructor(a, b);
JSAny? jsNew3(JSAny? ctor, JSAny? a, JSAny? b, JSAny? c) =>
    (ctor as JSFunction).callAsConstructor(a, b, c);

@JS('atob')
external String jsAtob(String encoded);

JSAny? jsWait(num ms) => newPromise(
  ((JSFunction resolve, JSFunction reject) {
    jsSetTimeout((() => resolve1(resolve, jsUndefined)).toJS, ms);
  }).toJS,
);

JSAny? jsRelease() => newPromise(
  ((JSFunction resolve, JSFunction reject) {
    final channel = web.MessageChannel();
    channel.port1.onmessage = ((web.Event _) {
      channel.port1.close();
      channel.port2.close();
      resolve1(resolve, jsUndefined);
    }).toJS;
    channel.port2.postMessage(null);
  }).toJS,
);

@JS('Promise.all')
external JSAny? promiseAll(JSAny? array);

@JS('Promise.resolve')
external JSAny? promiseResolve(JSAny? value);

JSAny? newPromise(JSFunction executor) => jsNew1(g('Promise'), executor);

JSAny? suppress(JSAny? promise) {
  (promise as JSObject).callMethod('catch'.toJS, ((JSAny? _) {}).toJS);
  return promise;
}

JSAny? then1(JSAny? promise, JSFunction onFulfilled) {
  return (promise as JSObject).callMethod('then'.toJS, onFulfilled);
}

JSAny? then2(JSAny? promise, JSFunction onFulfilled, JSFunction onRejected) {
  return (promise as JSObject).callMethod('then'.toJS, onFulfilled, onRejected);
}

@JS('String')
external String jsString(JSAny? value);

double jsNumber(JSAny? value) {
  if (value.isA<JSNumber>()) return (value as JSNumber).toDartDouble;
  return jsParseFloat(value);
}

bool jsTruthy(JSAny? value) => value.isTruthy.toDart;

JSAny? fromDart(Object? value) {
  if (value == null) return jsUndefined;
  if (value is String) return value.toJS;
  if (value is bool) return value.toJS;
  if (value is int) return value.toJS;
  if (value is double) return value.toJS;
  if (value is List) {
    return jsArray(value.map(fromDart));
  }
  throw ArgumentError('cannot convert $value');
}

JSAny? jsBool(bool value) => value.toJS;
JSAny? jsNum(num value) => value.toJS;
JSAny? jsStr(String value) => value.toJS;

JSAny? getProto(JSAny? value) => getp(value, '__proto__');

RegExp jsRegex(String source, [String flags = '']) =>
    RegExp(source, caseSensitive: !flags.contains('i'));

bool jsTest(RegExp regex, String input) => regex.hasMatch(input);

JSAny? jsSplit(JSAny? input, String separator) =>
    jsString(input).split(separator).map((s) => s.toJS).toList().toJS;

int jsIndexOf(JSAny? input, String needle) => jsString(input).indexOf(needle);

double mathCall(String name, num arg) {
  final fn = getp(g('Math'), name);
  return isFunction(fn)
      ? jsNumber((fn as JSFunction).callAsFunction(jsUndefined, arg.toJS))
      : 0;
}

@JS('Math.pow')
external double mathPow(num a, num b);

@JS('Math.PI')
external double get _pi;
double mathPI() => _pi;

double mathAbs(num a) => a.abs().toDouble();

@JS('Math.max')
external double mathMax(num a, num b);

@JS('Math.min')
external double mathMin(num a, num b);

@JS('Math.round')
external double mathRound(num a);

@JS('Math.floor')
external double mathFloor(num a);

@JS('setTimeout')
external JSAny? jsSetTimeout(JSFunction fn, num ms);

@JS('clearTimeout')
external void jsClearTimeout(JSAny? id);

JSAny? requestIdle(num timeout) {
  final idle = g('requestIdleCallback');
  if (!isFunction(idle)) return null;
  return newPromise(
    ((JSFunction resolve, JSFunction reject) {
      final options = jsObject();
      setp(options, 'timeout', timeout.toJS);
      (idle as JSFunction).callAsFunction(
        globalContext,
        ((JSAny? _) => resolve1(resolve, jsUndefined)).toJS,
        options,
      );
    }).toJS,
  );
}

JSAny? makeError(String name, String message) {
  final error = jsNew1(g('Error'), message.toJS);
  setp(error, 'name', name.toJS);
  return error;
}

@JS('Promise.reject')
external JSAny? rejectedPromise(JSAny? error);

JSAny? withIframeBridge(JSAny? setupPromise, JSAny? action) {
  JSAny? iframe;
  final result = then1(
    promiseResolve(setupPromise),
    ((JSAny? pair) {
      iframe = getp(pair, 'iframe');
      final (ok, value) = tryCall(action, jsUndefined, [
        iframe,
        getp(pair, 'window'),
      ]);
      return ok ? value : rejectedPromise(value);
    }).toJS,
  );
  return (result as JSObject).callMethod(
    'finally'.toJS,
    (() {
      final parent = getp(iframe, 'parentNode');
      if (parent.isDefinedAndNotNull) method(parent, 'removeChild', [iframe]);
    }).toJS,
  );
}

JSAny? makeLazyResult(
  JSAny? components,
  JSFunction hashFn,
  JSAny? confidence,
  String version,
) => _interop.callMethod(
  'lazyResult'.toJS,
  components,
  hashFn,
  confidence,
  version.toJS,
);

String fromCharCode2(int a, int b) => String.fromCharCodes([a, b]);

int dateYear() => DateTime.now().year;

double dateMonthOffset(int year, int month) =>
    -DateTime(year, month + 1).timeZoneOffset.inMinutes.toDouble();

JSAny? method(JSAny? obj, String name, [List<JSAny?> args = const []]) {
  if (obj.isUndefinedOrNull) return jsUndefined;
  final fn = getp(obj, name);
  if (!isFunction(fn)) return jsUndefined;
  return jsCall(fn, obj, args);
}

JSAny? ctor(JSAny? obj, String name) => getp(obj, name);

bool cssSupports(String property, String value) {
  final css = getp(jsWindow, 'CSS');
  final fn = getp(css, 'supports');
  if (!isFunction(fn)) return false;
  final result = jsCall(fn, css, [property.toJS, value.toJS]);
  return jsTruthy(result);
}

bool cssSupportsQuery(String query) {
  final css = getp(jsWindow, 'CSS');
  final fn = getp(css, 'supports');
  if (!isFunction(fn)) return false;
  final result = jsCall(fn, css, [query.toJS]);
  return jsTruthy(result);
}

bool matchMediaMatches(String query) {
  final fn = getp(jsWindow, 'matchMedia');
  if (!isFunction(fn)) {
    final globalFn = g('matchMedia');
    if (!isFunction(globalFn)) return false;
    final mq = jsCall(globalFn, jsWindow, [query.toJS]);
    return jsTruthy(getp(mq, 'matches'));
  }
  final mq = jsCall(fn, jsWindow, [query.toJS]);
  return jsTruthy(getp(mq, 'matches'));
}

void logDebug(String message) {
  final console = g('console');
  final log = getp(console, 'log');
  if (isFunction(log)) {
    jsCall(log, console, [message.toJS]);
  }
}
