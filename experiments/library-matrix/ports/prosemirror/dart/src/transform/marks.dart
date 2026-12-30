import 'dart:math';

import '../model/model.dart';
import 'step.dart';
import 'transform.dart';

final class _MarkRun {
  final Mark style;
  final int from;
  int to;
  int step;

  _MarkRun(this.style, this.from, this.to, this.step);
}

extension TransformMarks on Transform {
  void addMark(int from, int to, Mark mark) {
    final added = MarkSteps();
    doc.nodesBetween(from, to, (node, pos, parent) {
      if (node.isInline &&
          !mark.isInSet(node.marks) &&
          parent!.type.allowsMarkType(mark.type)) {
        final end = min(pos + node.nodeSize, to);
        added.add(AddMarkStep(max(pos, from), end, mark));
      }
      return true;
    });
    added.steps.forEach(step);
  }

  void removeMark(int from, int to, Mark mark) =>
      _removeMarks(from, to, mark.eq);

  void removeMarksOfType(int from, int to, MarkType type) =>
      _removeMarks(from, to, (mark) => identical(mark.type, type));

  void removeAllMarks(int from, int to) => _removeMarks(from, to, (_) => true);

  void _removeMarks(int from, int to, bool Function(Mark) select) {
    final matched = <_MarkRun>[];
    var step = 0;
    doc.nodesBetween(from, to, (node, pos, _) {
      if (!node.isInline || !node.isAtom) return true;
      step++;
      final end = min(pos + node.nodeSize, to);
      for (final style in node.marks.where(select)) {
        // A run of nodes with the same mark becomes one step.
        _MarkRun? found;
        for (final run in matched) {
          if (run.step == step - 1 && style.eq(run.style)) found = run;
        }
        if (found == null) {
          matched.add(_MarkRun(style, max(pos, from), end, step));
        } else {
          found.to = end;
          found.step = step;
        }
      }
      return true;
    });
    for (final run in matched) {
      this.step(RemoveMarkStep(run.from, run.to, run.style));
    }
  }
}

final _newline = RegExp(r'\r?\n|\r');

extension ClearIncompatible on Transform {
  /// Removes what a node of `parentType` cannot hold from the node at `pos`.
  void clearIncompatible(
    int pos,
    NodeType parentType, {
    ContentMatch? start,
    bool clearNewlines = true,
  }) {
    var match = start ?? parentType.contentMatch;
    final replacements = <Step>[];
    var current = pos + 1;
    for (final child in doc.nodeAt(pos)!.content.content) {
      final end = current + child.nodeSize;
      final allowed = match.matchType(child.type);
      if (allowed == null) {
        replacements.add(ReplaceStep(current, end, Slice.empty));
      } else {
        match = allowed;
        for (final mark in child.marks) {
          if (!parentType.allowsMarkType(mark.type)) {
            step(RemoveMarkStep(current, end, mark));
          }
        }
        if (clearNewlines &&
            child is TextNode &&
            parentType.whitespace != Whitespace.pre) {
          Slice? slice;
          for (final newline in _newline.allMatches(child.text)) {
            slice ??= Slice.closed(
              Fragment.of(
                parentType.schema.text(
                  ' ',
                  parentType.allowedMarks(child.marks),
                ),
              ),
            );
            replacements.add(
              ReplaceStep(
                current + newline.start,
                current + newline.end,
                slice,
              ),
            );
          }
        }
      }
      current = end;
    }
    if (!match.validEnd) {
      final fill = match.fillBefore(Fragment.empty, toEnd: true)!;
      replace(current, current, Slice.closed(fill));
    }
    replacements.reversed.forEach(step);
  }
}
