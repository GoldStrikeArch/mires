// Zod's checks: refinements that run on a value after its schema accepted the type.

import 'dart:js_interop';
import 'dart:math' as math;

import 'issue.dart';
import 'value.dart';

final _highSurrogate = NativeRegExp(r'[\uD800-\uDBFF]');
final _lineBreaks = NativeRegExp(r'[\t\n\r]', 'g');

abstract class Check {
  const Check(this.params);

  final Params params;

  void run(Payload payload);

  void push(Payload payload, Details details, {bool? resume}) =>
      payload.issues.add(Issue(details, payload.value, inst: params, resume: resume ?? !params.abort));
}

/// A check is only attached to schemas whose values it accepts, so other values never arrive.
abstract class NumberCheck extends Check {
  const NumberCheck(super.params);

  void test(Payload payload, double number);

  @override
  void run(Payload payload) {
    final number = doubleOf(payload.value);
    if (number != null) test(payload, number);
  }
}

abstract class TextCheck extends Check {
  const TextCheck(super.params);

  void test(Payload payload, String text);

  @override
  void run(Payload payload) {
    final text = stringOf(payload.value);
    if (text != null) test(payload, text);
  }
}

class LessThan extends NumberCheck {
  const LessThan(this.limit, super.params, {required this.inclusive});

  final double limit;
  final bool inclusive;

  @override
  void test(Payload payload, double number) {
    if (!(inclusive ? number <= limit : number < limit)) {
      push(payload, TooBig(Bound('number', limit, inclusive: inclusive)));
    }
  }
}

class GreaterThan extends NumberCheck {
  const GreaterThan(this.limit, super.params, {required this.inclusive});

  final double limit;
  final bool inclusive;

  @override
  void test(Payload payload, double number) {
    if (!(inclusive ? number >= limit : number > limit)) {
      push(payload, TooSmall(Bound('number', limit, inclusive: inclusive)));
    }
  }
}

class MultipleOf extends NumberCheck {
  const MultipleOf(this.divisor, super.params);

  static const _epsilon = 2.220446049250313e-16;

  final double divisor;

  @override
  void test(Payload payload, double number) {
    if (_floatSafeRemainder(number, divisor) != 0) push(payload, NotMultipleOf(divisor));
  }

  static double _floatSafeRemainder(double value, double step) {
    final ratio = value / step;
    final rounded = jsRound(ratio);
    final tolerance = 4 * _epsilon * math.max(ratio.abs(), 1);
    return (ratio - rounded).abs() < tolerance ? 0 : ratio - rounded;
  }
}

class SafeInteger extends NumberCheck {
  const SafeInteger(super.params);

  static const _maxSafeInteger = 9007199254740991.0;

  static Bound _bound(double limit) =>
      Bound('int', limit, note: 'Integers must be within the safe integer range.');

  @override
  void test(Payload payload, double number) {
    if (!number.isFinite || number.floorToDouble() != number) {
      push(payload, const InvalidType('int', format: 'safeint'), resume: false);
    } else if (number > _maxSafeInteger) {
      push(payload, TooBig(_bound(_maxSafeInteger)));
    } else if (number < -_maxSafeInteger) {
      push(payload, TooSmall(_bound(-_maxSafeInteger)));
    }
  }
}

/// The length checks run even after an issue, on any value that has a length.
abstract class LengthCheck extends Check {
  const LengthCheck(this.limit, super.params);

  final double limit;

  /// The length a container may have at most, if this check says so.
  double? get cap => null;

  /// Whether the code points of a text with this many UTF-16 units have to be counted.
  bool mustCount(int units);
  void test(Payload payload, String origin, double length);

  bool applies(Payload payload) => !lengthOf(payload.value).isUndefined;

  @override
  void run(Payload payload) {
    final text = stringOf(payload.value);
    if (text != null) {
      test(payload, 'string', (mustCount(text.length) ? _codePointLength(text) : text.length).toDouble());
    } else {
      final origin = itemsOf(payload.value) == null ? 'unknown' : 'array';
      test(payload, origin, numberOf(lengthOf(payload.value)));
    }
  }

  /// Zod's `codePointLength`: UTF-16 units, with each surrogate pair counted once.
  static int _codePointLength(String text) {
    var count = text.length;
    if (!_highSurrogate.test(text)) return count;
    for (var index = 0; index < text.length - 1; index++) {
      if (text.codeUnitAt(index) & 0xfc00 == 0xd800 && text.codeUnitAt(index + 1) & 0xfc00 == 0xdc00) {
        count--;
        index++;
      }
    }
    return count;
  }
}

class MaxLength extends LengthCheck {
  const MaxLength(super.limit, super.params);

  @override
  double? get cap => limit;

  @override
  bool mustCount(int units) => units > limit;

  @override
  void test(Payload payload, String origin, double length) {
    if (!(length <= limit)) push(payload, TooBig(Bound(origin, limit)));
  }
}

class MinLength extends LengthCheck {
  const MinLength(super.limit, super.params);

  @override
  bool mustCount(int units) => units >= limit && units < limit * 2;

  @override
  void test(Payload payload, String origin, double length) {
    if (!(length >= limit)) push(payload, TooSmall(Bound(origin, limit)));
  }
}

class ExactLength extends LengthCheck {
  const ExactLength(super.limit, super.params);

  @override
  double? get cap => limit;

  @override
  bool mustCount(int units) => units >= limit && units <= limit * 2;

  @override
  void test(Payload payload, String origin, double length) {
    if (length == limit && lengthOf(payload.value).typeofEquals('number')) return;
    final bound = Bound(origin, limit, exact: true);
    push(payload, length > limit ? TooBig(bound) : TooSmall(bound));
  }
}

class NamedFormat extends TextCheck {
  const NamedFormat(this.format, this.label, this.pattern, super.params);

  final String format;
  final String label;
  final NativeRegExp pattern;

  @override
  void test(Payload payload, String text) {
    if (!pattern.matches(text)) push(payload, InvalidFormat(NamedPattern(format, label, pattern.text)));
  }
}

class UrlFormat extends TextCheck {
  const UrlFormat(super.params);

  @override
  void test(Payload payload, String text) {
    final trimmed = text.jsTrim();
    if (canParseUrl(trimmed)) {
      payload.value = trimmed.replaceMatches(_lineBreaks, '').toJS;
    } else {
      push(payload, const InvalidFormat(NamedPattern('url', 'URL', null)));
    }
  }
}

class RegexFormat extends TextCheck {
  const RegexFormat(this.pattern, super.params);

  final NativeRegExp pattern;

  @override
  void test(Payload payload, String text) {
    if (!pattern.matches(text)) push(payload, InvalidFormat(Pattern(pattern.text)));
  }
}

class Includes extends TextCheck {
  const Includes(this.part, super.params);

  final String part;

  @override
  void test(Payload payload, String text) {
    if (!text.contains(part)) push(payload, InvalidFormat(Part(part)));
  }
}

class StartsWith extends TextCheck {
  const StartsWith(this.prefix, super.params);

  final String prefix;

  @override
  void test(Payload payload, String text) {
    if (!text.startsWith(prefix)) push(payload, InvalidFormat(Prefix(prefix)));
  }
}

class EndsWith extends TextCheck {
  const EndsWith(this.suffix, super.params);

  final String suffix;

  @override
  void test(Payload payload, String text) {
    if (!text.endsWith(suffix)) push(payload, InvalidFormat(Suffix(suffix)));
  }
}

class Overwrite extends TextCheck {
  const Overwrite(this.change) : super(const Params());

  final String Function(String text) change;

  @override
  void test(Payload payload, String text) => payload.value = change(text).toJS;
}

class Refine extends Check {
  const Refine(this.holds, this.path, super.params);

  final bool Function(JSAny? value) holds;
  final List<PathKey> path;

  @override
  void run(Payload payload) {
    if (holds(payload.value)) return;
    final issue = Issue(const Custom(), payload.value, inst: params, path: path.toList(), resume: !params.abort);
    payload.issues.add(issue);
  }
}

typedef AddIssue = void Function(PathKey key, String message);

class SuperRefine extends Check {
  const SuperRefine(this.refinement) : super(const Params());

  final void Function(JSAny? value, AddIssue addIssue) refinement;

  @override
  void run(Payload payload) => refinement(payload.value, (key, message) {
    payload.issues.add(Issue(const Custom(), payload.value, path: [key], message: message, resume: true));
  });
}
