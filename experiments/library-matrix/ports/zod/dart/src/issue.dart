// Issues and payloads.

import 'dart:js_interop';

import 'literal.dart';
import 'messages.dart';

sealed class PathKey {
  const PathKey();
}

final class Index extends PathKey {
  const Index(this.index);

  final double index;
}

final class Name extends PathKey {
  const Name(this.name);

  final String name;
}

class Bound {
  const Bound(this.origin, this.limit, {this.inclusive = true, this.exact = false, this.note});

  final String origin;
  final double limit;
  final bool inclusive;
  final bool exact;
  final String? note;
}

sealed class Format {
  const Format();
}

/// A format with a name in the messages; `url` has no pattern.
final class NamedPattern extends Format {
  const NamedPattern(this.format, this.label, this.pattern);

  final String format;
  final String label;
  final String? pattern;
}

final class Pattern extends Format {
  const Pattern(this.pattern);

  final String pattern;
}

final class Part extends Format {
  const Part(this.part);

  final String part;
}

final class Prefix extends Format {
  const Prefix(this.prefix);

  final String prefix;
}

final class Suffix extends Format {
  const Suffix(this.suffix);

  final String suffix;
}

sealed class Details {
  const Details();
}

final class InvalidType extends Details {
  const InvalidType(this.expected, {this.received, this.format});

  final String expected;
  final String? received;
  final String? format;
}

final class InvalidValue extends Details {
  const InvalidValue(this.values);

  final List<Literal> values;
}

final class TooBig extends Details {
  const TooBig(this.bound);

  final Bound bound;
}

final class TooSmall extends Details {
  const TooSmall(this.bound);

  final Bound bound;
}

final class InvalidFormat extends Details {
  const InvalidFormat(this.format);

  final Format format;
}

final class NotMultipleOf extends Details {
  const NotMultipleOf(this.divisor);

  final double divisor;
}

final class UnrecognizedKeys extends Details {
  const UnrecognizedKeys(this.keys);

  final List<String> keys;
}

final class InvalidKey extends Details {
  const InvalidKey(this.issues);

  final List<ZodIssue> issues;
}

final class InvalidUnion extends Details {
  const InvalidUnion(this.errors);

  final List<List<ZodIssue>> errors;
}

final class NoMatchingDiscriminator extends Details {
  const NoMatchingDiscriminator(this.discriminator, this.options);

  final String discriminator;
  final List<Literal> options;
}

final class Custom extends Details {
  const Custom();
}

/// An issue as `safeParse` reports it.
class ZodIssue {
  const ZodIssue(this.details, this.path, this.message);

  final Details details;
  final List<PathKey> path;
  final String message;
}

/// What the user passed to a schema or a check.
class Params {
  const Params({this.error, this.abort = false});

  final String? error;
  final bool abort;
}

/// An issue on its way out of the parsers.
class Issue {
  Issue(this.details, this.input, {this.inst, this.path, this.message, this.resume});

  final Details details;
  final JSAny? input;

  /// What raised it, and the schema that belongs to if that is a check.
  final Params? inst;
  Params? schema;
  List<PathKey>? path;
  final String? message;

  /// Zod's `continue`: a missing one aborts too, but only `false` stops the length checks.
  bool? resume;

  Issue clone({Details? details}) =>
      Issue(details ?? this.details, input, inst: inst, path: path?.toList(), message: message, resume: resume)
        ..schema = schema;

  /// Zod's `finalizeIssue`.
  ZodIssue finish() {
    final own = message;
    final given = own != null && own.isNotEmpty ? own : inst?.error ?? schema?.error;
    return ZodIssue(details, path ?? const [], given ?? describe(this));
  }
}

class Payload {
  Payload(this.value, [List<Issue>? issues]) : issues = issues ?? [];

  JSAny? value;
  final List<Issue> issues;
  bool aborted = false;

  /// The value is a container that is still being parsed further up.
  bool memo = false;

  bool isAborted([int start = 0]) {
    if (aborted) return true;
    for (var index = start; index < issues.length; index++) {
      if (issues[index].resume != true) return true;
    }
    return false;
  }

  bool get isExplicitlyAborted => aborted || issues.any((issue) => issue.resume == false);

  /// Takes over the issues of a child at [key]: `push(...prefixIssues(key, issues))`.
  void adopt(PathKey key, List<Issue> others) {
    for (final issue in others) {
      (issue.path ??= []).insert(0, key);
      issues.add(issue);
    }
  }

  void attachSchema(int start, Params params) {
    for (var index = start; index < issues.length; index++) {
      issues[index].schema ??= params;
    }
  }

  List<ZodIssue> finish() => [for (final issue in issues) issue.finish()];
}
