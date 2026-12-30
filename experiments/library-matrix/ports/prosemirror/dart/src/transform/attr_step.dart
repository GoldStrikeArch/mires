part of 'step.dart';

final class AttrStep extends Step {
  final int pos;
  final String attr;
  final Json value;

  AttrStep(this.pos, this.attr, this.value);

  factory AttrStep.fromJson(JsonObject json) => AttrStep(
    _position(json, 'pos', 'AttrStep'),
    json.string('attr') ?? _invalid('AttrStep'),
    json['value'] ?? const JsonNull(),
  );

  @override
  String get id => 'attr';

  @override
  StepResult apply(Node doc) {
    final node = doc.nodeAt(pos);
    if (node == null) return Failed("No node at attribute step's position");
    final Node updated;
    try {
      updated = node.type.create(
        attrs: {...node.attrs, attr: value},
        marks: node.marks,
      );
    } on ValidationException catch (error) {
      return Failed(error.message);
    }
    return _replaceNode(doc, pos, updated);
  }

  @override
  Step invert(Node doc) => AttrStep(pos, attr, doc.nodeAt(pos)!.attrs[attr]!);

  @override
  Step? mapThrough(Mappable mapping) =>
      switch (_mapNodePosition(mapping, pos)) {
        null => null,
        final pos => AttrStep(pos, attr, value),
      };

  @override
  Map<String, Json> get _fields => {
    'pos': JsonNumber(pos),
    'attr': JsonString(attr),
    'value': value,
  };
}

/// Sets an attribute of the document node itself.
final class DocAttrStep extends Step {
  final String attr;
  final Json value;

  DocAttrStep(this.attr, this.value);

  factory DocAttrStep.fromJson(JsonObject json) => DocAttrStep(
    json.string('attr') ?? _invalid('DocAttrStep'),
    json['value'] ?? const JsonNull(),
  );

  @override
  String get id => 'docAttr';

  @override
  StepResult apply(Node doc) {
    try {
      return Applied(
        doc.type.create(
          attrs: {...doc.attrs, attr: value},
          content: doc.content,
          marks: doc.marks,
        ),
      );
    } on ValidationException catch (error) {
      return Failed(error.message);
    }
  }

  @override
  Step invert(Node doc) => DocAttrStep(attr, doc.attrs[attr]!);

  @override
  Step mapThrough(Mappable mapping) => this;

  @override
  Map<String, Json> get _fields => {'attr': JsonString(attr), 'value': value};
}
