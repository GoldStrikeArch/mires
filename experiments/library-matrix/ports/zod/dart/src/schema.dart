import 'dart:js_interop';

import 'check.dart';
import 'issue.dart';
import 'lazy_prop.dart';
import 'literal.dart';
import 'memo.dart';

/// What a schema makes of an absent key.
enum OptIn { required, optional, defaulted }

/// How sure the walk is that a schema contains itself; the surest answer of the parts wins.
enum Recursion { not, assumed, proven }

/// What all schemas share: facts about them, [run] with its checks, and [safeParse].
abstract class Schema {
  Schema([this.params = const Params(), this.checks = const []]);

  final Params params;
  final List<Check> checks;

  late final LazyProp<OptIn> _optin = LazyProp(OptIn.required, findOptin);
  late final LazyProp<bool> _optionalOut = LazyProp(false, findOptionalOut);
  late final LazyProp<Values?> _values = LazyProp(null, findValues);
  late final LazyProp<PropValues?> _propValues = LazyProp(null, findPropValues);
  bool? _isRecursive;

  OptIn findOptin() => OptIn.required;
  bool findOptionalOut() => false;
  Values? findValues() => null;
  PropValues? findPropValues() => null;

  OptIn get optin => _optin.value;

  /// `optout === "optional"`: the output may lack the key.
  bool get isOptionalOut => _optionalOut.value;

  /// Every value the schema accepts, when that is a finite list.
  Values? get values => _values.value;

  /// The finite lists of values of an object's fields, for discriminators.
  PropValues? get propValues => _propValues.value;

  /// The schemas inside this one; `null` when it is not resolved yet.
  Iterable<Schema>? get parts => const [];

  Payload parse(Payload payload, Context context);

  Payload run(Payload payload, Context context) {
    final result = parse(payload, context);
    return checks.isEmpty || result.memo ? result : _runChecks(result);
  }

  Payload _runChecks(Payload payload) {
    var aborted = payload.isAborted();
    for (final check in checks) {
      final runs = check is LengthCheck ? !payload.isExplicitlyAborted && check.applies(payload) : !aborted;
      if (!runs) continue;
      final start = payload.issues.length;
      check.run(payload);
      if (payload.issues.length == start) continue;
      payload.attachSchema(start, params);
      aborted = aborted || payload.isAborted(start);
    }
    return payload;
  }

  Payload invalidType(Payload payload, String expected) => fail(payload, InvalidType(expected));

  Payload fail(Payload payload, Details details, {List<PathKey>? path, bool? resume}) =>
      payload..issues.add(Issue(details, payload.value, inst: params, path: path, resume: resume));

  /// Zod's `isRecursive`: whether the schema's parts lead back to it.
  Recursion recursion(Set<Schema> stack) {
    final known = _isRecursive;
    if (known != null) return known ? Recursion.proven : Recursion.not;
    if (!stack.add(this)) return Recursion.proven;
    final parts = this.parts;
    var result = parts == null ? Recursion.assumed : Recursion.not;
    for (final part in parts ?? const <Schema>[]) {
      if (result == Recursion.proven) break;
      final answer = part.recursion(stack);
      if (answer.index > result.index) result = answer;
    }
    stack.remove(this);
    // An assumed answer must not outlive the resolution that settles it.
    if (result != Recursion.assumed) _isRecursive = result == Recursion.proven;
    return result;
  }

  Payload safeParse(JSAny? value) => run(Payload(value), Context());
}
