// The user-written functions of libraries/zod/functions.mjs.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'check.dart';
import 'issue.dart';
import 'value.dart';

Never unknown(String kind, String name) => throw ArgumentError('unknown $kind $name');

JSAny? Function(JSAny?, Payload) transform(String name) => switch (name) {
  'size' => (value, _) => (stringOf(value)?.length ?? itemsOf(value)?.length)?.toJS,
  'cents' => (value, _) => jsRound((value as JSNumber).toDartDouble * 100).toJS,
  'upper' => (value, _) => (value as JSString).toDart.toUpperCase().toJS,
  'split' => (value, _) => [for (final part in (value as JSString).toDart.split(',')) part.toJS].toJS,
  'wrap' => (value, _) => JSObject()..['value'] = value,
  'fullName' => (value, _) {
    final person = value as JSObject;
    return '${textOf(person['first'])} ${textOf(person['last'])}'.toJS;
  },
  'toNumber' => _toNumber,
  _ => unknown('transform', name),
};

JSAny? _toNumber(JSAny? value, Payload payload) {
  final number = numberOf(value);
  if (!number.isNaN) return number.toJS;
  payload.issues.add(Issue(const Custom(), value, path: [], message: 'Not a number'));
  return undefined;
}

bool Function(JSAny?) refinement(String name) => switch (name) {
  'even' => (value) => (value as JSNumber).toDartDouble % 2 == 0,
  'noSpaces' => (value) => !(value as JSString).toDart.contains(' '),
  'passwordsMatch' => (value) {
    final form = value as JSObject;
    return form['password'].strictEquals(form['confirm']).toDart;
  },
  'endAfterStart' => (value) {
    final range = value as JSObject;
    return numberOf(range['end']) >= numberOf(range['start']);
  },
  'notEmpty' => (value) => (value as JSObject).keys.isNotEmpty,
  _ => unknown('refinement', name),
};

void Function(JSAny?, AddIssue) superRefinement(String name) => switch (name) {
  'uniqueItems' => _uniqueItems,
  'totalMatches' => _totalMatches,
  _ => unknown('super refinement', name),
};

void _uniqueItems(JSAny? value, AddIssue addIssue) {
  final items = (value as JSArray<JSAny?>).toDart;
  for (final (index, item) in items.indexed) {
    if (items.indexOf(item) < index) addIssue(Index(index.toDouble()), 'Duplicate item at $index');
  }
}

void _totalMatches(JSAny? value, AddIssue addIssue) {
  final order = value as JSObject;
  var sum = 0.0;
  for (final item in (order['items'] as JSArray<JSObject>).toDart) {
    sum += numberOf(item['qty']) * numberOf(item['price']);
  }
  if ((sum - numberOf(order['total'])).abs() > 0.005) {
    addIssue(const Name('total'), 'Total does not match the items');
  }
}
