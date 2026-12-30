// The full results for `detail`.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'digest.dart';
import 'issue.dart';
import 'value.dart';

JSObject success(JSAny? value) => JSObject()
  ..['success'] = true.toJS
  ..['data'] = value;

JSObject failure(List<ZodIssue> issues) => JSObject()
  ..['success'] = false.toJS
  ..['issues'] = _showAll(issues)
  ..['flat'] = _flatten(issues);

JSArray<JSObject> _showAll(List<ZodIssue> issues) => issues.map(_show).toList().toJS;

JSAny _keyValue(PathKey key) => switch (key) {
  Index(:final index) => index.toJS,
  Name(:final name) => name.toJS,
};

/// An issue with its fields in the order of libraries/zod/program.mjs.
JSObject _show(ZodIssue issue) {
  final shown = JSObject()..['code'] = codeOf(issue.details).toJS;
  switch (issue.details) {
    case InvalidType(:final expected, :final received, :final format):
      shown['expected'] = expected.toJS;
      if (received != null) shown['received'] = received.toJS;
      if (format != null) shown['format'] = format.toJS;
    case InvalidValue(:final values):
      shown['values'] = [for (final literal in values) literal.value].toJS;
    case TooBig(:final bound):
      _showBound(shown, 'maximum', bound);
    case TooSmall(:final bound):
      _showBound(shown, 'minimum', bound);
    case InvalidFormat(:final format):
      _showFormat(shown, format);
    case NotMultipleOf(:final divisor):
      shown['origin'] = 'number'.toJS;
      shown['divisor'] = divisor.toJS;
    case UnrecognizedKeys(:final keys):
      shown['keys'] = [for (final key in keys) key.toJS].toJS;
    case InvalidKey(:final issues):
      shown['origin'] = 'record'.toJS;
      shown['issues'] = _showAll(issues);
    case InvalidUnion(:final errors):
      shown['errors'] = errors.map(_showAll).toList().toJS;
    case NoMatchingDiscriminator(:final discriminator, :final options):
      shown['discriminator'] = discriminator.toJS;
      shown['options'] = [for (final literal in options) literal.value].toJS;
      shown['note'] = 'No matching discriminator'.toJS;
      shown['errors'] = JSArray();
    case Custom():
  }
  return shown
    ..['path'] = issue.path.map(_keyValue).toList().toJS
    ..['message'] = issue.message.toJS;
}

void _showBound(JSObject shown, String limitKey, Bound bound) {
  shown['origin'] = bound.origin.toJS;
  shown[limitKey] = bound.limit.toJS;
  shown['inclusive'] = bound.inclusive.toJS;
  if (bound.exact) shown['exact'] = true.toJS;
  if (bound.note case final note?) shown['note'] = note.toJS;
}

void _showFormat(JSObject shown, Format format) {
  final (name, key, text) = switch (format) {
    NamedPattern(:final format, :final pattern) => (format, 'pattern', pattern),
    Pattern(:final pattern) => ('regex', 'pattern', pattern),
    Part(:final part) => ('includes', 'includes', part),
    Prefix(:final prefix) => ('starts_with', 'prefix', prefix),
    Suffix(:final suffix) => ('ends_with', 'suffix', suffix),
  };
  shown['format'] = name.toJS;
  if (text == null) return;
  shown['origin'] = 'string'.toJS;
  shown[key] = text.toJS;
}

/// Zod's `flattenError`.
JSObject _flatten(List<ZodIssue> issues) {
  final formErrors = JSArray<JSAny?>();
  final fieldErrors = JSObject();
  for (final ZodIssue(:path, :message) in issues) {
    var messages = formErrors;
    if (path.isNotEmpty) {
      final name = textOf(_keyValue(path.first));
      if (!fieldErrors.hasOwn(name)) fieldErrors[name] = JSArray();
      messages = fieldErrors[name] as JSArray<JSAny?>;
    }
    messages.add(message.toJS);
  }
  return JSObject()
    ..['formErrors'] = formErrors
    ..['fieldErrors'] = fieldErrors;
}
