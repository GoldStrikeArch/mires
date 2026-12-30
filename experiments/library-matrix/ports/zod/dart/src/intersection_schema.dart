// Zod's intersection, with `mergeValues`.

import 'dart:convert';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'check.dart';
import 'issue.dart';
import 'memo.dart';
import 'schema.dart';
import 'value.dart';

sealed class _Merge {}

class _Merged extends _Merge {
  _Merged(this.value);

  final JSAny? value;
}

/// The path at which the two sides differ.
class _Conflict extends _Merge {
  _Conflict(this.path);

  final List<Object> path;
}

_Merge _mergeValues(JSAny? a, JSAny? b) {
  if (a.strictEquals(b).toDart) return _Merged(a);
  if ((fieldsOf(a), fieldsOf(b)) case (final a?, final b?) when a.isPlain && b.isPlain) return _mergeFields(a, b);
  if ((itemsOf(a), itemsOf(b)) case (final a?, final b?) when a.length == b.length) return _mergeItems(a, b);
  return _Conflict([]);
}

_Merge _mergeFields(JSObject a, JSObject b) {
  List<String> keys(JSObject fields) => fields.keys.where((key) => key != '__proto__').toList();
  final bKeys = keys(b);
  final shared = keys(a).where(bKeys.contains);
  final merged = JSObject();
  for (final key in keys(a)) {
    merged[key] = a[key];
  }
  for (final key in bKeys) {
    merged[key] = b[key];
  }
  for (final key in shared) {
    switch (_mergeValues(a[key], b[key])) {
      case _Merged(:final value):
        merged[key] = value;
      case _Conflict(:final path):
        return _Conflict([key, ...path]);
    }
  }
  return _Merged(merged);
}

_Merge _mergeItems(JSArray<JSAny?> a, JSArray<JSAny?> b) {
  final merged = JSArray<JSAny?>();
  for (var index = 0; index < a.length; index++) {
    switch (_mergeValues(a[index], b[index])) {
      case _Merged(:final value):
        merged.add(value);
      case _Conflict(:final path):
        return _Conflict([index, ...path]);
    }
  }
  return _Merged(merged);
}

/// Which sides rejected a key. It counts as rejected only when both did.
class _Rejected {
  bool left = false;
  bool right = false;
}

class IntersectionSchema extends Schema {
  IntersectionSchema(this.left, this.right, List<Check> checks) : super(const Params(), checks);

  final Schema left;
  final Schema right;

  @override
  Iterable<Schema> get parts => [left, right];

  @override
  Payload parse(Payload payload, Context context) {
    final input = payload.value;
    final leftResult = left.run(Payload(input), context);
    final rightResult = right.run(Payload(input), context);
    _reconcileKeys(payload, leftResult, rightResult);
    switch (_mergeValues(leftResult.value, rightResult.value)) {
      case _Merged(:final value):
        payload.value = value;
      case _Conflict(:final path) when !payload.isAborted():
        throw StateError('Unmergable intersection. Error path: ${jsonEncode(path)}');
      case _Conflict():
    }
    return payload;
  }

  static void _reconcileKeys(Payload payload, Payload left, Payload right) {
    final rejections = <String, _Rejected>{};
    final keyIssues = <String, Issue>{};
    (Issue, List<String>)? unrecognized;

    void collect(Issue issue, void Function(_Rejected rejected) reject) {
      switch ((issue.details, issue.path ?? const <PathKey>[])) {
        case (UnrecognizedKeys(:final keys), []):
          unrecognized ??= (issue, keys);
          for (final key in keys) {
            reject(rejections[key] ??= _Rejected());
          }
        case (InvalidKey(), [final key]):
          final name = switch (key) {
            Name(:final name) => name,
            Index(:final index) => textOf(index.toJS),
          };
          keyIssues[name] ??= issue;
          reject(rejections[name] ??= _Rejected());
        default:
          payload.issues.add(issue);
      }
    }

    for (final issue in left.issues) {
      collect(issue, (rejected) => rejected.left = true);
    }
    for (final issue in right.issues) {
      collect(issue, (rejected) => rejected.right = true);
    }

    final both = [
      for (final MapEntry(:key, value: rejected) in rejections.entries)
        if (rejected.left && rejected.right) key,
    ];
    var aggregated = const <String>[];
    if (unrecognized case (final issue, final known)) {
      aggregated = both.where(known.contains).toList();
      if (aggregated.isNotEmpty) payload.issues.add(issue.clone(details: UnrecognizedKeys(aggregated)));
    }
    for (final key in both) {
      if (aggregated.contains(key)) continue;
      if (keyIssues[key] case final issue?) payload.issues.add(issue);
    }
  }
}
