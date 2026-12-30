// Entry of the Dart port: the seeded program of
// libraries/prosemirror/program.mjs. The input is read in place through a
// dart:js_interop extension type. dart2js emits a classic script, so main()
// publishes `run` on globalThis.__matrixExports for the builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'model/model.dart';
import 'program/author.dart';
import 'program/collaboration.dart';
import 'program/commands.dart';
import 'program/content.dart';
import 'program/hash.dart';
import 'program/probes.dart';
import 'program/random.dart';
import 'program/specs.dart';
import 'transform/transform.dart';

extension type Input._(JSObject _) implements JSObject {
  external int get seed;
  external int get salt;
  external int get blocks;
  external int get edits;
  external int get undo;
  external int get rounds;
  external int get burst;
  external JSArray<JSString> get expressions;
  external bool get probe;
  external bool get detail;
}

JSObject _object(Map<String, JSAny?> fields) {
  final object = JSObject();
  fields.forEach(object.setProperty);
  return object;
}

extension on JSObject {
  void setProperty(String name, JSAny? value) => this[name] = value;
}

JSAny? _json(Json json) => switch (json) {
  JsonNull() => null,
  JsonBool(:final value) => value.toJS,
  JsonNumber(:final value) => value.toJS,
  JsonString(:final value) => value.toJS,
  JsonArray(:final items) => [for (final item in items) _json(item)].toJS,
  JsonObject(:final fields) => _object(
    fields.map((name, value) => MapEntry(name, _json(value))),
  ),
};

JSArray<JSAny?> _steps(Iterable<Step> steps) =>
    [for (final step in steps) _json(step.toJson())].toJS;

JSArray<JSNumber> _numbers(List<int> numbers) =>
    [for (final number in numbers) number.toJS].toJS;

JSArray<JSString> _strings(List<String> strings) =>
    [for (final string in strings) string.toJS].toJS;

List<int> _describe(Node doc) {
  doc.check();
  final size = doc.content.size;
  final text = doc.content.textBetween(
    0,
    size,
    blockSeparator: '\n',
    leafText: '\ufffc',
  );
  return [
    size,
    doc.childCount,
    signed(hashNode(0, doc)),
    signed(hashString(0, text)),
  ];
}

JSArray<JSNumber>? _difference(Node a, Node b) {
  final Node(content: fragmentA) = a;
  final Node(content: fragmentB) = b;
  final start = findDiffStart(fragmentA, fragmentB);
  if (start == null) return null;
  final end = findDiffEnd(
    fragmentA,
    fragmentB,
    fragmentA.size,
    fragmentB.size,
  )!;
  return _numbers([start, end.a, end.b]);
}

JSObject run(Input input) {
  final schema = Schema(nodeSpecs, markSpecs);
  final random = Mulberry32(input.seed);
  final writer = Mulberry32(input.seed + input.salt);
  final content = Content(schema, random, writer);
  final editing = Editing(random, Commands(content));

  final expressions = [
    for (final source in input.expressions.toDart)
      message(() => ContentMatch.parse(source.toDart, schema.nodes)),
  ];
  final start = content.document(input.blocks);
  final probes = input.probe ? probe(content, start) : const <String>[];

  final author = Author(start);
  for (var i = 0; i < input.edits; i++) {
    editing.edit(author);
  }
  final edited = author.doc;
  final saved = Node.fromJson(schema, edited.toJson());

  final tr = Transform(edited);
  final undone = replay(tr, author.done, input.undo, inverseOf);
  final middle = tr.doc;
  replay(tr, undone, undone.length, stepOf);

  var shared = tr.doc;
  final rounds = <Round>[];
  for (var i = 0; i < input.rounds; i++) {
    final round = collaborate(schema, editing, shared, input.burst);
    rounds.add(round);
    shared = round.doc;
  }
  final history = compress(author.log.map(stepOf));

  return _object({
    'expressions': _strings(expressions),
    'probes': _strings(probes),
    'phases': [
      for (final doc in [start, edited, middle]) _numbers(_describe(doc)),
    ].toJS,
    'operations': [
      for (final Tally(:applied, :idle, :rejected) in editing.tallies)
        _numbers([applied, idle, rejected]),
    ].toJS,
    'steps': _numbers([
      author.log.length,
      history.length,
      author.done.length,
      undone.length,
    ]),
    'differences': [
      _difference(start, edited),
      _difference(edited, middle),
      _difference(edited, shared),
    ].toJS,
    'restored': [saved.eq(edited).toJS, tr.doc.eq(edited).toJS].toJS,
    'rounds': [
      for (final round in rounds)
        <JSAny>[
          round.first.toJS,
          round.sent.toJS,
          round.second.toJS,
          round.rebased.length.toJS,
          round.cursor.toJS,
          for (final number in _describe(round.doc)) number.toJS,
          round.equal.toJS,
        ].toJS,
    ].toJS,
    'hash': signed(editing.hash).toJS,
    if (input.detail)
      'detail': _object({
        'start': _json(start.toJson()),
        'steps': _steps(history),
        'rejections': _strings(editing.rejections),
        'edited': _json(edited.toJson()),
        'middle': middle.toString().toJS,
        'rebased': [for (final round in rounds) _steps(round.rebased)].toJS,
        'shared': _json(shared.toJson()),
      }),
  });
}

void main() {
  globalContext['__matrixExports'] = JSObject()..['run'] = run.toJS;
}
