// The untyped JavaScript values Zod reads and builds, and the host functions it calls on them.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

/// Dart takes `undefined` for `null`, so values are told apart with `isUndefined` and `isNull`.
@JS()
external JSAny? get undefined;

@JS('String')
external String textOf(JSAny? value);

@JS('Number')
external double numberOf(JSAny? value);

@JS('Boolean')
external bool booleanOf(JSAny? value);

@JS('Math.round')
external double jsRound(double value);

@JS('Array')
extension type _Array._(JSArray<JSAny?> _) implements JSArray<JSAny?> {
  external _Array.ofLength(int length);
}

JSArray<JSAny?> arrayOfLength(int length) => _Array.ofLength(length);

@JS('Array.isArray')
external bool _isArray(JSAny? value);

@JS('Object')
extension type _Object._(JSObject _) implements JSObject {
  external static JSArray<JSString> keys(JSObject object);
  external static JSObject assign(JSObject target, JSObject source);
  external static JSAny? getPrototypeOf(JSObject object);
}

@JS('Reflect.ownKeys')
external JSArray<JSString> _ownKeys(JSObject object);

@JS('Object.prototype.hasOwnProperty.call')
external bool _hasOwn(JSObject object, String key);

@JS('Object.prototype.propertyIsEnumerable.call')
external bool _isEnumerable(JSObject object, String key);

@JS('URL.canParse')
external bool canParseUrl(String text);

/// Dart's own [RegExp] takes no flags as text and does not print as a literal.
@JS('RegExp')
extension type NativeRegExp._(JSObject _) implements JSObject {
  external NativeRegExp(String source, [String flags]);
  external set lastIndex(int index);
  external bool test(String text);

  bool matches(String text) {
    lastIndex = 0;
    return test(text);
  }

  String get text => textOf(this);
}

extension type _Text(JSString _) implements JSString {
  external String trim();
  external String replace(NativeRegExp pattern, String replacement);
}

extension HostText on String {
  /// Dart's own [trim] removes other characters.
  String jsTrim() => _Text(toJS).trim();
  String replaceMatches(NativeRegExp pattern, String replacement) => _Text(toJS).replace(pattern, replacement);
}

extension Fields on JSObject {
  List<String> get keys => _Object.keys(this).toDart.cast<String>();
  List<String> get ownKeys => _ownKeys(this).toDart.cast<String>();
  bool hasOwn(String key) => _hasOwn(this, key);
  bool isEnumerable(String key) => _isEnumerable(this, key);

  JSObject? get _constructor {
    final constructor = this['constructor'];
    return constructor.typeofEquals('function') ? constructor as JSObject : null;
  }

  /// Zod's `isPlainObject`: not an instance of a class.
  bool get isPlain {
    final constructor = _constructor;
    if (constructor == null) return true;
    return fieldsOf(constructor['prototype'])?.hasOwn('isPrototypeOf') ?? false;
  }

  /// The name of the class of an object that is not a plain one.
  String? get className {
    if (_Object.getPrototypeOf(this).strictEquals(_Object.getPrototypeOf(JSObject())).toDart) return null;
    final constructor = _constructor;
    return constructor == null ? null : textOf(constructor['name']);
  }
}

/// The value as an object that is neither `null` nor an array.
JSObject? fieldsOf(JSAny? value) =>
    value != null && value.typeofEquals('object') && !_isArray(value) ? value as JSObject : null;

/// The value as an array.
JSArray<JSAny?>? itemsOf(JSAny? value) => _isArray(value) ? value as JSArray<JSAny?> : null;

/// `length` of any value that has one, which need not be a number.
JSAny? lengthOf(JSAny? value) {
  if (value.typeofEquals('string')) return (value as JSString).toDart.length.toJS;
  final isObject = value != null && (value.typeofEquals('object') || value.typeofEquals('function'));
  return isObject ? (value as JSObject)['length'] : undefined;
}

String? stringOf(JSAny? value) => value.typeofEquals('string') ? (value as JSString).toDart : null;

double? doubleOf(JSAny? value) => value.typeofEquals('number') ? (value as JSNumber).toDartDouble : null;

/// Zod's `shallowClone`, for the values a default can have here.
JSAny? shallowClone(JSAny? value) {
  final fields = fieldsOf(value);
  if (fields != null && fields.isPlain) return _Object.assign(JSObject(), fields);
  return itemsOf(value)?.toDart.toList().toJS ?? value;
}
