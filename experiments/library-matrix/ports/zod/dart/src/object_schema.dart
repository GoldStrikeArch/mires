import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'issue.dart';
import 'literal.dart';
import 'memo.dart';
import 'primitives.dart';
import 'schema.dart';
import 'value.dart';

/// Zod's interpreted object parser.
class ObjectSchema extends Container {
  ObjectSchema(this.shape, this.catchall, super.params, super.checks);

  final Map<String, Schema> shape;
  final Schema? catchall;

  late final List<MapEntry<String, Schema>> _fields = shape.entries.toList();
  late final Set<String> _keySet = shape.keys.toSet();

  @override
  Iterable<Schema> get parts => [...shape.values, ?catchall];

  @override
  PropValues findPropValues() => {
    for (final MapEntry(:key, value: field) in shape.entries)
      if (field.values case final values?)
        key: {...values, if (field.optin != OptIn.required) Literal.undefinedLiteral},
  };

  @override
  Payload parseParts(Payload payload, Context context) {
    final input = fieldsOf(payload.value);
    if (input == null) return invalidType(payload, 'object');
    final output = JSObject();
    payload.value = context.alloc(input, output);
    for (final MapEntry(:key, value: field) in _fields) {
      if (key == '__proto__') continue;
      final optin = field.optin;
      final isOptionalOut = field.isOptionalOut;
      final result = field.run(Payload(input[key]), context);
      _handleProperty(payload, output, key, input, optin, isOptionalOut, result);
    }
    final catchall = this.catchall;
    if (catchall != null) _handleCatchall(payload, output, input, context, catchall);
    return payload;
  }

  static void _handleProperty(
    Payload payload,
    JSObject output,
    String key,
    JSObject input,
    OptIn optin,
    bool isOptionalOut,
    Payload result,
  ) {
    final present = input.has(key);
    final failed = result.issues.isNotEmpty;
    if (!present && isOptionalOut && (optin == OptIn.optional || (failed && optin != OptIn.required))) return;
    if (failed) payload.adopt(Name(key), result.issues);
    if (!present && optin == OptIn.required) {
      if (!failed) payload.issues.add(Issue(const InvalidType('nonoptional'), undefined, path: [Name(key)]));
    } else if (!result.value.isUndefined || present || (optin == OptIn.defaulted && !isOptionalOut)) {
      output[key] = result.value;
    }
  }

  void _handleCatchall(Payload payload, JSObject output, JSObject input, Context context, Schema catchall) {
    final unrecognized = <String>[];
    final optin = catchall.optin;
    final isOptionalOut = catchall.isOptionalOut;
    for (final key in input.keys) {
      if (_keySet.contains(key)) continue;
      if (catchall is NeverSchema) {
        unrecognized.add(key);
      } else if (key != '__proto__') {
        final result = catchall.run(Payload(input[key]), context);
        _handleProperty(payload, output, key, input, optin, isOptionalOut, result);
      }
    }
    if (unrecognized.isNotEmpty) {
      payload.issues.add(Issue(UnrecognizedKeys(unrecognized), input, inst: params, resume: true));
    }
  }
}
