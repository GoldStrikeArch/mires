import 'dart:math';

import '../model/model.dart';
import 'step_map.dart';

part 'attr_step.dart';
part 'mark_step.dart';
part 'replace_step.dart';

sealed class StepResult {
  /// Applies a replacement, and turns content that does not fit into a failure.
  factory StepResult.fromReplace(Node doc, int from, int to, Slice slice) {
    try {
      return Applied(doc.replace(from, to, slice));
    } on ReplaceException catch (error) {
      return Failed(error.message);
    }
  }
}

final class Applied implements StepResult {
  final Node doc;

  Applied(this.doc);
}

final class Failed implements StepResult {
  final String message;

  Failed(this.message);
}

/// An atomic change of a document that can be inverted, mapped through other
/// changes and serialized.
sealed class Step {
  const Step();

  factory Step.fromJson(Schema schema, Json? json) {
    final id = json is JsonObject ? json.string('stepType') : null;
    if (json is! JsonObject || id == null) _invalid('Step');
    final decode =
        _decoders[id] ??
        (throw ProseMirrorException('No step type $id defined'));
    return decode(schema, json);
  }

  static final _decoders = <String, Step Function(Schema, JsonObject)>{
    'replace': ReplaceStep.fromJson,
    'replaceAround': ReplaceAroundStep.fromJson,
    'addMark': AddMarkStep.fromJson,
    'removeMark': RemoveMarkStep.fromJson,
    'markSet': MarkSetStep.fromJson,
    'addNodeMark': AddNodeMarkStep.fromJson,
    'removeNodeMark': RemoveNodeMarkStep.fromJson,
    'attr': (_, json) => AttrStep.fromJson(json),
    'docAttr': (_, json) => DocAttrStep.fromJson(json),
  };

  String get id;

  StepResult apply(Node doc);

  StepMap get map => StepMap.empty;

  /// The step that undoes this one; `doc` is the document before it.
  Step invert(Node doc);

  /// The step with its positions mapped, or null if its content was deleted.
  Step? mapThrough(Mappable mapping);

  /// One step with the effect of this one and `other` after it, where that is
  /// simple.
  Step? merge(Step other) => null;

  Json toJson() => JsonObject({'stepType': JsonString(id), ..._fields});

  Map<String, Json> get _fields;
}

Never _invalid(String name) =>
    throw ProseMirrorException('Invalid input for $name.fromJSON');

int _position(JsonObject json, String field, String name) =>
    json.integer(field) ?? _invalid(name);
