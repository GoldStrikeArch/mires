part of 'step.dart';

Fragment _mapInline(
  Fragment fragment,
  Node parent,
  Node Function(Node child, Node parent) change,
) {
  Node map(Node node) {
    final child = node.content.size > 0
        ? node.copy(_mapInline(node.content, node, change))
        : node;
    return child.isInline ? change(child, parent) : child;
  }

  return Fragment.from([for (final node in fragment.content) map(node)]);
}

/// A step that changes one mark on the inline content of a range.
sealed class InlineMarkStep extends Step {
  final int from;
  final int to;
  final Mark mark;

  InlineMarkStep(this.from, this.to, this.mark);

  InlineMarkStep withRange(int from, int to);

  @override
  InlineMarkStep? mapThrough(Mappable mapping) {
    final start = mapping.map(from);
    final end = mapping.map(to, -1);
    return start >= end ? null : withRange(start, end);
  }

  bool isSameChange(InlineMarkStep other) =>
      other.id == id && other.mark.eq(mark);

  @override
  Step? merge(Step other) =>
      other is InlineMarkStep &&
          isSameChange(other) &&
          from <= other.to &&
          to >= other.from
      ? withRange(min(from, other.from), max(to, other.to))
      : null;

  @override
  Map<String, Json> get _fields => {
    'mark': mark.toJson(),
    'from': JsonNumber(from),
    'to': JsonNumber(to),
  };
}

final class AddMarkStep extends InlineMarkStep {
  AddMarkStep(super.from, super.to, super.mark);

  factory AddMarkStep.fromJson(Schema schema, JsonObject json) => AddMarkStep(
    _position(json, 'from', 'AddMarkStep'),
    _position(json, 'to', 'AddMarkStep'),
    Mark.fromJson(schema, json['mark']),
  );

  @override
  String get id => 'addMark';

  @override
  AddMarkStep withRange(int from, int to) => AddMarkStep(from, to, mark);

  @override
  StepResult apply(Node doc) {
    final old = doc.slice(from, to);
    final start = doc.resolve(from);
    final content = _mapInline(
      old.content,
      start.node(start.sharedDepth(to)),
      (node, parent) => node.isAtom && parent.type.allowsMarkType(mark.type)
          ? node.withMarks(mark.addToSet(node.marks))
          : node,
    );
    final slice = Slice(content, old.openStart, old.openEnd);
    return StepResult.fromReplace(doc, from, to, slice);
  }

  @override
  Step invert(Node doc) {
    final steps = MarkSteps();
    doc.nodesBetween(from, to, (node, pos, _) {
      if (node.isInline && node.isAtom) {
        final added = mark.addToSet(node.marks);
        if (!Mark.sameSet(added, node.marks)) {
          final start = max(from, pos);
          final end = min(to, pos + node.nodeSize);
          steps.add(RemoveMarkStep(start, end, mark));
          for (final old in node.marks) {
            if (!old.isInSet(added)) steps.add(AddMarkStep(start, end, old));
          }
        }
      }
      return true;
    });
    return steps.combined;
  }
}

final class RemoveMarkStep extends InlineMarkStep {
  RemoveMarkStep(super.from, super.to, super.mark);

  factory RemoveMarkStep.fromJson(Schema schema, JsonObject json) =>
      RemoveMarkStep(
        _position(json, 'from', 'RemoveMarkStep'),
        _position(json, 'to', 'RemoveMarkStep'),
        Mark.fromJson(schema, json['mark']),
      );

  @override
  String get id => 'removeMark';

  @override
  RemoveMarkStep withRange(int from, int to) => RemoveMarkStep(from, to, mark);

  @override
  StepResult apply(Node doc) {
    final old = doc.slice(from, to);
    final content = _mapInline(
      old.content,
      doc,
      (node, _) => node.withMarks(mark.removeFromSet(node.marks)),
    );
    final slice = Slice(content, old.openStart, old.openEnd);
    return StepResult.fromReplace(doc, from, to, slice);
  }

  @override
  Step invert(Node doc) {
    final steps = MarkSteps();
    doc.nodesBetween(from, to, (node, pos, _) {
      if (node.isInline && node.isAtom && mark.isInSet(node.marks)) {
        final end = min(to, pos + node.nodeSize);
        steps.add(AddMarkStep(max(from, pos), end, mark));
      }
      return true;
    });
    return steps.combined;
  }
}

/// Collects mark steps, and extends the last one when the next is of the same
/// kind and starts at its end.
final class MarkSteps {
  final List<InlineMarkStep> steps = [];

  void add(InlineMarkStep step) {
    final last = steps.lastOrNull;
    if (last != null && last.to == step.from && last.isSameChange(step)) {
      steps.last = step.withRange(last.from, step.to);
    } else {
      steps.add(step);
    }
  }

  /// One step for all.
  Step get combined => steps.length == 1 ? steps.first : MarkSetStep(steps);
}

/// Several mark steps that are applied as one. None of them moves a position.
final class MarkSetStep extends Step {
  final List<InlineMarkStep> steps;

  MarkSetStep(this.steps);

  factory MarkSetStep.fromJson(Schema schema, JsonObject json) {
    final steps = <InlineMarkStep>[];
    if (json['steps'] case JsonArray(:final items) when items.every(_isMark)) {
      for (final item in items) {
        steps.add(Step.fromJson(schema, item) as InlineMarkStep);
      }
      return MarkSetStep(steps);
    }
    throw const ProseMirrorException('Invalid JSON for MarkSetStep');
  }

  static bool _isMark(Json json) =>
      json is JsonObject &&
      const {'addMark', 'removeMark'}.contains(json.string('stepType'));

  @override
  String get id => 'markSet';

  @override
  StepResult apply(Node doc) {
    for (final step in steps) {
      switch (step.apply(doc)) {
        case Applied(doc: final next):
          doc = next;
        case final Failed failed:
          return failed;
      }
    }
    return Applied(doc);
  }

  @override
  Step invert(Node doc) => MarkSetStep([
    for (final step in steps)
      ...switch (step.invert(doc)) {
        MarkSetStep(:final steps) => steps,
        final step => [step as InlineMarkStep],
      },
  ]);

  @override
  Step? mapThrough(Mappable mapping) {
    final mapped = [for (final step in steps) ?step.mapThrough(mapping)];
    return mapped.isEmpty ? null : MarkSetStep(mapped);
  }

  @override
  Map<String, Json> get _fields => {
    'steps': JsonArray([for (final step in steps) step.toJson()]),
  };
}

/// Replaces the node at `pos` by `updated` without content; the content stays
/// as the open end of the slice.
StepResult _replaceNode(Node doc, int pos, Node updated) {
  final slice = Slice(Fragment.of(updated), 0, updated.isLeaf ? 0 : 1);
  return StepResult.fromReplace(doc, pos, pos + 1, slice);
}

/// Maps the position of a node. Null if the node was deleted.
int? _mapNodePosition(Mappable mapping, int pos) {
  final result = mapping.mapResult(pos);
  return result.deletedAfter ? null : result.pos;
}

final class AddNodeMarkStep extends Step {
  final int pos;
  final Mark mark;

  AddNodeMarkStep(this.pos, this.mark);

  factory AddNodeMarkStep.fromJson(Schema schema, JsonObject json) =>
      AddNodeMarkStep(
        _position(json, 'pos', 'AddNodeMarkStep'),
        Mark.fromJson(schema, json['mark']),
      );

  @override
  String get id => 'addNodeMark';

  @override
  StepResult apply(Node doc) {
    final node = doc.nodeAt(pos);
    if (node == null) return Failed("No node at mark step's position");
    final marks = mark.addToSet(node.marks);
    return _replaceNode(
      doc,
      pos,
      node.type.create(attrs: node.attrs, marks: marks),
    );
  }

  @override
  Step invert(Node doc) {
    final marks = doc.nodeAt(pos)?.marks;
    if (marks != null) {
      final added = mark.addToSet(marks);
      if (added.length == marks.length) {
        final replaced = marks.where((old) => !old.isInSet(added)).firstOrNull;
        return AddNodeMarkStep(pos, replaced ?? mark);
      }
    }
    return RemoveNodeMarkStep(pos, mark);
  }

  @override
  Step? mapThrough(Mappable mapping) =>
      switch (_mapNodePosition(mapping, pos)) {
        null => null,
        final pos => AddNodeMarkStep(pos, mark),
      };

  @override
  Map<String, Json> get _fields => {
    'pos': JsonNumber(pos),
    'mark': mark.toJson(),
  };
}

final class RemoveNodeMarkStep extends Step {
  final int pos;
  final Mark mark;

  RemoveNodeMarkStep(this.pos, this.mark);

  factory RemoveNodeMarkStep.fromJson(Schema schema, JsonObject json) =>
      RemoveNodeMarkStep(
        _position(json, 'pos', 'RemoveNodeMarkStep'),
        Mark.fromJson(schema, json['mark']),
      );

  @override
  String get id => 'removeNodeMark';

  @override
  StepResult apply(Node doc) {
    final node = doc.nodeAt(pos);
    if (node == null) return Failed("No node at mark step's position");
    final marks = mark.removeFromSet(node.marks);
    return _replaceNode(
      doc,
      pos,
      node.type.create(attrs: node.attrs, marks: marks),
    );
  }

  @override
  Step invert(Node doc) {
    final node = doc.nodeAt(pos);
    return node != null && mark.isInSet(node.marks)
        ? AddNodeMarkStep(pos, mark)
        : this;
  }

  @override
  Step? mapThrough(Mappable mapping) =>
      switch (_mapNodePosition(mapping, pos)) {
        null => null,
        final pos => RemoveNodeMarkStep(pos, mark),
      };

  @override
  Map<String, Json> get _fields => {
    'pos': JsonNumber(pos),
    'mark': mark.toJson(),
  };
}
