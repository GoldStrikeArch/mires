import '../model/model.dart';
import '../transform/transform.dart';
import 'content.dart';

/// The value as text, or the message of the exception that it ends with.
String message(Object? Function() run) {
  try {
    return run().toString();
  } on ProseMirrorException catch (error) {
    return error.message;
  }
}

JsonObject _node(String type, [Map<String, Json> fields = const {}]) =>
    JsonObject({'type': JsonString(type), ...fields});

JsonObject _step(String type, [Map<String, Json> fields = const {}]) =>
    JsonObject({'stepType': JsonString(type), ...fields});

/// Invalid calls, slices and JSON.
List<String> probe(Content content, Node doc) {
  final schema = content.schema;
  final size = doc.content.size;
  const one = JsonNumber(1);
  const two = JsonNumber(2);
  const x = JsonString('x');
  Node block(String type, List<Node> nodes) =>
      schema.node(type, content: Fragment.from(nodes));
  final p = block('paragraph', [schema.text('a"b\n😀')]);
  final deep = Slice(Fragment.of(block('blockquote', [p])), 2, 2);
  Node edited(void Function(Transform tr) edit) {
    final tr = Transform(doc);
    edit(tr);
    return tr.doc;
  }

  Node readNode(Json json) => Node.fromJson(schema, json);
  Step readStep(Json json) => Step.fromJson(schema, json);
  return [
    () => schema.node('nope'),
    () => schema.text(''),
    () => schema.textType.create(),
    () => content.image.create(),
    () => content.image.create(attrs: {'src': const JsonNumber(5)}),
    () => content.image.create(
      attrs: const {'src': JsonString('/'), 'alt': JsonBool(false)},
    ),
    () => schema.marks['comment']!.create({}).type.name,
    () => block('paragraph', [p]),
    () => block('code_block', [
      schema.text('x', [content.em]),
      schema.text('y'),
    ]),
    () => doc.resolve(size + 1),
    () => doc.resolve(size),
    () => doc.resolve(0).before(),
    () => doc.resolve(0).after(),
    () => doc.nodeAt(size + 3),
    () => doc.replace(0, 0, deep),
    () => doc.replace(0, 0, Slice(Fragment.of(p), 0, 1)),
    () => deep,
    () => deep.eq(Slice.fromJson(schema, deep.toJson())),
    () => Slice.maxOpen(deep.content),
    () => edited((tr) => tr.setBlockType(0, size, content.blockquote)),
    () => edited((tr) => tr.setNodeMarkup(0, content.table)),
    () => edited((tr) => tr.step(ReplaceStep(0, size, Slice.empty))),
    () => readNode(const JsonNull()),
    () => readNode(_node('text')),
    () => readNode(_node('nope')),
    () => readNode(_node('paragraph', {'content': x})),
    () => readNode(_node('paragraph', {'marks': x})),
    () => readNode(
      _node('text', {
        'text': x,
        'marks': JsonArray([_node('nope')]),
      }),
    ),
    () => readNode(
      _node('heading', {
        'attrs': const JsonObject({'level': JsonString('1')}),
      }),
    ),
    () => readNode(
      _node('heading', {
        'attrs': const JsonObject({'level': JsonNumber(4)}),
        'content': JsonArray([
          _node('text', {'text': x}),
        ]),
      }),
    ),
    () => readStep(const JsonObject({})),
    () => readStep(_step('nope')),
    () =>
        readStep(_step('replace', {'from': const JsonString('1'), 'to': two})),
    () => readStep(_step('replaceAround', {'from': one, 'to': two})),
    () => readStep(_step('addMark', {'from': one})),
    () => readStep(_step('attr', {'pos': one})),
    () => readStep(
      _step('markSet', {
        'steps': JsonArray([_step('attr')]),
      }),
    ),
  ].map(message).toList();
}
