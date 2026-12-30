// Zod's memoizer: a recursive container parses each input object once per call, which is what lets cyclic input end.
// A container that is not recursive takes its memo out on the first parse.

import 'dart:js_interop';

import 'issue.dart';
import 'schema.dart';

/// The output of an input object. [issues] is `null` until the container is finished.
class _Entry {
  _Entry(this.output);

  final JSObject output;
  List<Issue>? issues;
}

typedef _Bucket = Expando<_Entry>;

/// What one `safeParse` call shares: Zod's `ctx` with the memoizer's state on it.
class Context {
  late final Map<Schema, _Bucket> _buckets = Map.identity();
  Expando<bool>? _backEdges;

  /// Set right before a container parses and cleared right after, so that [alloc] registers only for the visit in
  /// progress.
  _Bucket? _handoff;
  final List<_Entry> _open = [];

  /// Registers the empty output of the container that is being parsed.
  JSObject alloc(JSObject input, JSObject output) {
    final bucket = _handoff;
    if (bucket != null) {
      _handoff = null;
      _open.add(bucket[input] = _Entry(output));
    }
    return output;
  }

  Payload _visit(_Bucket bucket, JSObject input, Payload payload, Payload Function(Payload, Context) parse) {
    final entry = bucket[input];
    if (entry != null) return _recall(payload, entry);
    _handoff = bucket;
    final depth = _open.length;
    final result = parse(payload, this);
    _handoff = null;
    // A container that rejected its input outright allocated nothing.
    if (_open.length > depth) _open.removeLast().issues = [for (final issue in result.issues) issue.clone()];
    return result;
  }

  Payload _recall(Payload payload, _Entry entry) {
    payload.value = entry.output;
    final issues = entry.issues;
    if (issues != null) {
      payload.issues.addAll(issues.map((issue) => issue.clone()));
    } else {
      payload.memo = true;
      (_backEdges ??= Expando())[entry.output] = true;
    }
    return payload;
  }

  /// Stops a transform that would read a container before it is finished.
  void guard(JSAny? value) {
    final edges = _backEdges;
    if (edges != null && value.typeofEquals('object') && value != null && edges[value] != null) {
      throw StateError('Cannot parse a reference cycle that closes through a transform');
    }
  }
}

enum _State { unknown, rechecked, recursive, detached }

/// A schema whose values have parts.
abstract class Container extends Schema {
  Container(super.params, super.checks);

  _State _state = _State.unknown;
  (Context, _Bucket)? _last;

  Payload parseParts(Payload payload, Context context);

  @override
  Payload parse(Payload payload, Context context) {
    if (_state == _State.unknown || _state == _State.rechecked) {
      _state = switch (recursion(Set.identity())) {
        Recursion.not => _State.detached,
        Recursion.assumed when _state == _State.unknown => _State.rechecked,
        Recursion.assumed || Recursion.proven => _State.recursive,
      };
    }
    final input = payload.value;
    if (_state == _State.detached || input == null || !input.typeofEquals('object')) {
      return parseParts(payload, context);
    }
    return context._visit(_bucket(context), input as JSObject, payload, parseParts);
  }

  _Bucket _bucket(Context context) {
    if (_last case (final known, final bucket) when identical(known, context)) return bucket;
    final bucket = context._buckets[this] ??= Expando();
    _last = (context, bucket);
    return bucket;
  }
}
