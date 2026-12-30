import 'dart:math';

import '../model/model.dart';
import 'fitter.dart';
import 'mapping.dart';
import 'step.dart';

export 'mapping.dart';
export 'marks.dart' hide ClearIncompatible;
export 'replace_range.dart';
export 'step.dart' hide MarkSteps;
export 'step_map.dart';
export 'structure.dart';

/// A document with the steps that made it from an earlier one.
final class Transform {
  Node _doc;
  final List<Step> steps = [];

  /// The documents before each step.
  final List<Node> docs = [];
  final Mapping mapping = Mapping();

  Transform(this._doc);

  Node get doc => _doc;
  bool get docChanged => steps.isNotEmpty;

  /// Applies a step that must not fail.
  void step(Step step) {
    if (maybeStep(step) case Failed(:final message)) {
      throw TransformException(message);
    }
  }

  StepResult maybeStep(Step step) {
    final result = step.apply(_doc);
    if (result is Applied) {
      docs.add(_doc);
      steps.add(step);
      mapping.appendMap(step.map);
      _doc = result.doc;
    }
    return result;
  }

  /// The smallest range of the current document that covers all changes.
  ({int from, int to})? changedRange() {
    var from = 1000000000;
    var to = -1000000000;
    for (final (i, map) in mapping.maps.indexed) {
      if (i > 0) {
        from = map.map(from);
        to = map.map(to, -1);
      }
      map.forEach((_, _, start, end) {
        from = min(from, start);
        to = max(to, end);
      });
    }
    return from == 1000000000 ? null : (from: from, to: to);
  }

  void replace(int from, int to, [Slice? slice]) {
    final step = replaceStep(_doc, from, to, slice ?? Slice.empty);
    if (step != null) this.step(step);
  }

  void replaceWith(int from, int to, Node node) =>
      replace(from, to, Slice.closed(Fragment.of(node)));

  void delete(int from, int to) => replace(from, to);

  void insert(int pos, Node node) => replaceWith(pos, pos, node);

  void setNodeAttribute(int pos, String attr, Json value) =>
      step(AttrStep(pos, attr, value));

  void setDocAttribute(String attr, Json value) =>
      step(DocAttrStep(attr, value));

  void addNodeMark(int pos, Mark mark) => step(AddNodeMarkStep(pos, mark));

  void removeNodeMark(int pos, Mark mark) {
    if (mark.isInSet(_nodeAt(pos).marks)) step(RemoveNodeMarkStep(pos, mark));
  }

  void removeNodeMarks(int pos, MarkType type) {
    final marks = _nodeAt(pos).marks;
    for (final mark in marks.reversed) {
      if (identical(mark.type, type)) step(RemoveNodeMarkStep(pos, mark));
    }
  }

  Node _nodeAt(int pos) =>
      _doc.nodeAt(pos) ??
      (throw ProseMirrorException('No node at position $pos'));
}
