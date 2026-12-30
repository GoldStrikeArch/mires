import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'issue.dart';
import 'literal.dart';
import 'memo.dart';
import 'schema.dart';
import 'value.dart';

final _numeric = NativeRegExp(r'^-?\d+(?:\.\d+)?$');

/// Zod's record parser.
class RecordSchema extends Container {
  RecordSchema(this.keySchema, this.valueSchema, super.params, super.checks);

  final Schema keySchema;
  final Schema valueSchema;

  @override
  Iterable<Schema> get parts => [keySchema, valueSchema];

  @override
  Payload parseParts(Payload payload, Context context) {
    final input = fieldsOf(payload.value);
    if (input == null || !input.isPlain) return invalidType(payload, 'record');
    final values = keySchema.values;
    final output = JSObject();
    payload.value = context.alloc(input, output);
    if (values != null) {
      _parseListed(payload, output, input, context, values);
    } else {
      _parseOpen(payload, output, input, context);
    }
    return payload;
  }

  /// The key schema lists its keys, so each must be there and no other may.
  void _parseListed(Payload payload, JSObject output, JSObject input, Context context, Values values) {
    final known = <String>{};
    for (final literal in values) {
      final PathKey path;
      switch (literal.key) {
        case final String name:
          path = Name(name);
        case final double number:
          path = Index(number);
        default:
          continue;
      }
      final key = literal.value;
      final name = textOf(key);
      known.add(name);
      if (name == '__proto__') continue;
      final result = keySchema.run(Payload(key), context);
      if (result.issues.isNotEmpty) {
        _invalidKey(payload, result, path, key);
      } else {
        _store(payload, output, input, context, result.value, name, path);
      }
    }
    final unrecognized = [
      for (final key in input.keys)
        if (!known.contains(key)) key,
    ];
    if (unrecognized.isNotEmpty) {
      payload.issues.add(Issue(UnrecognizedKeys(unrecognized), input, inst: params, resume: true));
    }
  }

  void _parseOpen(Payload payload, JSObject output, JSObject input, Context context) {
    for (final key in input.ownKeys) {
      if (key == '__proto__' || !input.isEnumerable(key)) continue;
      var result = keySchema.run(Payload(key.toJS), context);
      if (_numeric.test(key) && result.issues.isNotEmpty) {
        final retry = keySchema.run(Payload(numberOf(key.toJS).toJS), context);
        if (retry.issues.isEmpty) result = retry;
      }
      if (result.issues.isNotEmpty) {
        _invalidKey(payload, result, Name(key), key.toJS);
      } else {
        _store(payload, output, input, context, result.value, key, Name(key));
      }
    }
  }

  void _invalidKey(Payload payload, Payload result, PathKey key, JSAny? input) =>
      payload.issues.add(Issue(InvalidKey(result.finish()), input, inst: params, path: [key]));

  /// Parses the value of [name] and stores it under the key the key schema gave.
  void _store(
    Payload payload,
    JSObject output,
    JSObject input,
    Context context,
    JSAny? outputKey,
    String name,
    PathKey path,
  ) {
    final key = textOf(outputKey);
    if (key == '__proto__') return;
    final result = valueSchema.run(Payload(input[name]), context);
    if (result.issues.isNotEmpty) payload.adopt(path, result.issues);
    output[key] = result.value;
  }
}
