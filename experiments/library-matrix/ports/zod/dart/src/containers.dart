// Arrays and tuples.

import 'dart:js_interop';

import 'check.dart';
import 'issue.dart';
import 'memo.dart';
import 'schema.dart';
import 'value.dart';

void _storeItem(Payload payload, JSArray<JSAny?> output, int index, Payload result) {
  if (result.issues.isNotEmpty) payload.adopt(Index(index.toDouble()), result.issues);
  output[index] = result.value;
}

class ArraySchema extends Container {
  ArraySchema(this.element, super.params, super.checks);

  final Schema element;

  late final double _cap = _sizeCaps.fold(double.infinity, (least, check) => least < check.limit ? least : check.limit);

  @override
  Iterable<Schema> get parts => [element];

  /// Zod's `sizeCaps`: the leading length checks. A later check may rewrite the value.
  Iterable<LengthCheck> get _sizeCaps =>
      checks.takeWhile((check) => check is LengthCheck).cast<LengthCheck>().where((check) => check.cap != null);

  @override
  Payload parseParts(Payload payload, Context context) {
    final items = itemsOf(payload.value);
    if (items == null) return invalidType(payload, 'array');
    final length = items.length;
    if (_failedCap(length) case final check?) return _failSize(payload, check);
    final output = arrayOfLength(length);
    payload.value = context.alloc(items, output);
    for (var index = 0; index < length; index++) {
      _storeItem(payload, output, index, element.run(Payload(items[index]), context));
    }
    return payload;
  }

  /// Zod's `capSize`: an oversized array fails its size check before any element is parsed.
  Check? _failedCap(int length) =>
      length > _cap ? _sizeCaps.where((check) => length > check.limit).firstOrNull : null;

  Payload _failSize(Payload payload, Check check) {
    final start = payload.issues.length;
    check.run(payload);
    if (payload.issues.length > start) payload.issues[start].resume = false;
    return payload..attachSchema(start, params);
  }
}

class TupleSchema extends Container {
  TupleSchema(this.items, this.rest, super.params, super.checks);

  final List<Schema> items;
  final Schema? rest;

  @override
  Iterable<Schema> get parts => [...items, ?rest];

  /// The first index from which every item may be absent.
  int _optionalStart(bool Function(Schema item) omittable) => items.lastIndexWhere((item) => !omittable(item)) + 1;

  @override
  Payload parseParts(Payload payload, Context context) {
    final input = itemsOf(payload.value);
    if (input == null) return invalidType(payload, 'tuple');
    final output = JSArray<JSAny?>();
    payload.value = context.alloc(input, output);
    final length = input.length;
    final optinStart = _optionalStart((item) => item.optin != OptIn.required);
    final optoutStart = _optionalStart((item) => item.isOptionalOut);
    final rest = this.rest;
    Issue sizeIssue(Details details) => Issue(details, input, inst: params);
    if (rest == null && length < optinStart) {
      return payload..issues.add(sizeIssue(TooSmall(Bound('array', optinStart.toDouble()))));
    }
    if (rest == null && length > items.length) {
      payload.issues.add(sizeIssue(TooBig(Bound('array', items.length.toDouble()))));
    }
    final results = [
      for (final (index, item) in items.indexed) item.run(Payload(index < length ? input[index] : undefined), context),
    ];
    if (rest != null) {
      for (var index = items.length; index < length; index++) {
        _storeItem(payload, output, index, rest.run(Payload(input[index]), context));
      }
    }
    return _finish(payload, output, results, length, optoutStart);
  }

  /// Zod's `handleTupleResults`: an absent optional tail is cut off instead of filled.
  Payload _finish(Payload payload, JSArray<JSAny?> output, List<Payload> results, int length, int optoutStart) {
    for (final (index, result) in results.indexed) {
      final absentTail = index >= length && index >= optoutStart;
      if (absentTail && (items[index].optin == OptIn.optional || result.issues.isNotEmpty)) {
        output.length = index;
        break;
      }
      _storeItem(payload, output, index, result);
    }
    var last = output.length - 1;
    while (last >= length && items[last].isOptionalOut && output[last].isUndefined) {
      output.length = last;
      last--;
    }
    return payload;
  }
}
