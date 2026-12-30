// Entry of the Dart port: the seeded program of
// libraries/excalidraw/program.mjs. dart2js emits a classic script, so main()
// publishes `run` on globalThis.__matrixExports for the builder's facade.

import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'element/element.dart';
import 'element/element_bounds.dart';
import 'element/seeded_random.dart';
import 'history/history.dart';
import 'program/editor.dart';
import 'program/generator.dart';
import 'program/hash.dart';
import 'program/input.dart';
import 'program/random.dart';
import 'scene/scene.dart';

/// In the order of the weights.
enum _Action {
  click,
  marquee,
  drag,
  resize,
  rotate,
  group,
  ungroup,
  reorder,
  create,
  restyle,
  remove,
  undo,
  redo,
}

_Action _nextAction(Mulberry32 random, List<int> weights, int total) {
  var rest = random.below(total);
  var i = 0;
  while (rest >= weights[i]) {
    rest -= weights[i++];
  }
  return _Action.values[i];
}

List<Element> _perform(_Action action, Editor editor, History history) {
  List<Element> recorded(List<Element> elements) {
    history.record();
    return elements;
  }

  List<Element> travelled(bool hasMoved) {
    if (!hasMoved) return const [];
    editor.clearSelection();
    return editor.scene.visible;
  }

  return switch (action) {
    .undo => travelled(history.undo()),
    .redo => travelled(history.redo()),
    .create => recorded(editor.create()),
    _ when editor.scene.visible.isEmpty => const [],
    .click => editor.click(),
    .marquee => editor.marquee(),
    .drag => recorded(editor.drag()),
    .resize => recorded(editor.resize()),
    .rotate => recorded(editor.rotate()),
    .group => recorded(editor.group()),
    .ungroup => recorded(editor.ungroup()),
    .reorder => recorded(editor.reorder()),
    .restyle => recorded(editor.restyle()),
    .remove => recorded(editor.remove()),
  };
}

JSObject _object(Map<String, JSAny> fields) {
  final object = JSObject();
  for (final MapEntry(:key, :value) in fields.entries) {
    object[key] = value;
  }
  return object;
}

JSArray<JSNumber> _numbers(List<num> numbers) =>
    [for (final number in numbers) number.toJS].toJS;

JSArray<JSString> _strings(List<String> strings) =>
    [for (final string in strings) string.toJS].toJS;

JSObject _describe(Element element) => _object({
  'id': element.id.toJS,
  'type': element.kind.name.toJS,
  'x': element.x.toJS,
  'y': element.y.toJS,
  'width': element.width.toJS,
  'height': element.height.toJS,
  'angle': element.angle.toJS,
  'strokeColor': element.strokeColor.toJS,
  'backgroundColor': element.backgroundColor.toJS,
  'fillStyle': element.fillStyle.toJS,
  'strokeWidth': element.strokeWidth.toJS,
  'strokeStyle': element.strokeStyle.name.toJS,
  'roughness': element.roughness.toJS,
  'opacity': element.opacity.toJS,
  'groupIds': _strings(element.groupIds),
  'index': (element.index ?? '').toJS,
  'seed': element.seed.toJS,
  'version': element.version.toJS,
  'versionNonce': element.versionNonce.toJS,
  'roundness': element.roundness.code.toJS,
  'isDeleted': element.isDeleted.toJS,
  'points': [
    for (final point in element.points) _numbers([point.x, point.y]),
  ].toJS,
});

JSObject run(Input input) {
  reseedNonces(input.seed);
  final random = Mulberry32(input.seed);
  final generator = Generator(random, input.prefix, input.spread);
  final scene = Scene([
    for (var i = 0; i < input.shapes; i++) generator.element(),
  ]);
  final history = History(scene);
  final editor = Editor(scene, random, generator, input);
  final weights = [for (final weight in input.weights.toDart) weight.toDartInt];
  final total = weights.fold(0, (sum, weight) => sum + weight);
  final counts = <int>[];
  final hashes = <int>[];
  for (var step = 0; step < input.steps; step++) {
    final action = _nextAction(random, weights, total);
    final elements = _perform(action, editor, history);
    counts.add(elements.length);
    hashes.add(hashPlacements(elements));
  }
  final bounds = commonBounds(scene.visible);
  return _object({
    'counts': _numbers(counts),
    'hashes': _numbers(hashes),
    'hash': hashScene(scene.elements).toJS,
    'visible': scene.visible.length.toJS,
    'bounds': _numbers([bounds.minX, bounds.minY, bounds.maxX, bounds.maxY]),
    'history': _numbers([history.undoDepth, history.redoDepth]),
    if (input.detail) ...{
      'elements': [for (final element in scene.elements) _describe(element)]
          .toJS,
      'selection': _strings([
        for (final element in editor.selected) element.id,
      ]),
    },
  });
}

void main() {
  globalContext['__matrixExports'] = JSObject()..['run'] = run.toJS;
}
