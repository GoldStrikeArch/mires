import 'dart:math';

import '../model/model.dart';
import 'fitter.dart';
import 'transform.dart';

bool _definesContent(NodeType type) =>
    type.spec.defining || type.spec.definingForContent;

extension ReplaceRange on Transform {
  /// Replaces a range the way a user expects from a paste, which may cover more
  /// than the given range.
  void replaceRange(int from, int to, Slice slice) {
    if (slice.size == 0) return deleteRange(from, to);
    final start = doc.resolve(from);
    final end = doc.resolve(to);
    if (fitsTrivially(start, end, slice)) {
      return step(ReplaceStep(from, to, slice));
    }
    final targetDepths = _coveredDepths(start, end);
    if (targetDepths.lastOrNull == 0) targetDepths.removeLast();
    // A negative depth stands for replacing from before that depth to `to`, not
    // for the whole node.
    var preferredTarget = -(start.depth + 1);
    targetDepths.insert(0, preferredTarget);
    // Prefer a covering depth that is not outside of a defining node, and add
    // the negative depths that `from` is at the start of.
    for (var d = start.depth, pos = start.pos - 1; d > 0; d--, pos--) {
      final spec = start.node(d).type.spec;
      if (spec.defining || spec.definingAsContext || spec.isolating) break;
      if (targetDepths.contains(d)) {
        preferredTarget = d;
      } else if (start.before(d) == pos) {
        targetDepths.insert(1, -d);
      }
    }
    final preferredTargetIndex = targetDepths.indexOf(preferredTarget);

    final leftNodes = <Node?>[];
    var content = slice.content;
    for (var i = 0; i <= slice.openStart; i++) {
      final node = content.firstChild;
      leftNodes.add(node);
      if (node != null) content = node.content;
    }
    // Cover the defining textblocks directly above, possibly past a textblock
    // that is not defining.
    var preferredDepth = slice.openStart;
    for (var d = preferredDepth - 1; d >= 0; d--) {
      final leftNode = leftNodes[d]!;
      final defines = _definesContent(leftNode.type);
      if (defines &&
          !leftNode.sameMarkup(start.node(preferredTarget.abs() - 1))) {
        preferredDepth = d;
      } else if (defines || !leftNode.type.isTextblock) {
        break;
      }
    }

    // Try each depth of the slice at each target depth, starting with the
    // preferred ones.
    for (var j = slice.openStart; j >= 0; j--) {
      final openDepth = (j + preferredDepth + 1) % (slice.openStart + 1);
      final insert = leftNodes[openDepth];
      if (insert == null) continue;
      for (var i = 0; i < targetDepths.length; i++) {
        final target =
            targetDepths[(i + preferredTargetIndex) % targetDepths.length];
        final depth = target.abs();
        final parent = start.node(depth - 1);
        final index = start.index(depth - 1);
        if (parent.canReplaceWith(index, index, insert.type, insert.marks)) {
          final closed = _closeFragment(
            slice.content,
            0,
            slice.openStart,
            openDepth,
            null,
          );
          return replace(
            start.before(depth),
            target < 0 ? to : end.after(depth),
            Slice(closed, openDepth, slice.openEnd),
          );
        }
      }
    }

    final startSteps = steps.length;
    for (final depth in targetDepths.reversed) {
      replace(from, to, slice);
      if (steps.length > startSteps) break;
      if (depth < 0) continue;
      from = start.before(depth);
      to = end.after(depth);
    }
  }

  /// Replaces a range by a node, which goes next to its parent when `from` is
  /// at the edge of it.
  void replaceRangeWith(int from, int to, Node node) {
    if (!node.isInline &&
        from == to &&
        doc.resolve(from).parent.content.size > 0) {
      from = to = insertPoint(doc, from, node.type) ?? from;
    }
    replaceRange(from, to, Slice.closed(Fragment.of(node)));
  }

  /// Deletes a range, and the nodes around it that it covers.
  void deleteRange(int from, int to) {
    var start = doc.resolve(from);
    var end = doc.resolve(to);

    // From the start of one textblock to the start of another: move out of the
    // start of both.
    if (start.parent.isTextblock &&
        end.parent.isTextblock &&
        start.start() != end.start() &&
        start.parentOffset == 0 &&
        end.parentOffset == 0) {
      final shared = start.sharedDepth(to);
      if (!_isIsolated(start, shared) && !_isIsolated(end, shared)) {
        from = _leaveStarts(start);
        to = _leaveStarts(end);
        start = doc.resolve(from);
        end = doc.resolve(to);
      }
    }

    final covered = _coveredDepths(start, end);
    for (final (i, depth) in covered.indexed) {
      final last = i == covered.length - 1;
      if (last && depth == 0 || start.node(depth).type.contentMatch.validEnd) {
        return delete(start.start(depth), end.end(depth));
      }
      if (depth > 0 &&
          (last ||
              start
                  .node(depth - 1)
                  .canReplace(
                    start.index(depth - 1),
                    end.indexAfter(depth - 1),
                  ))) {
        return delete(start.before(depth), end.after(depth));
      }
    }
    for (var d = 1; d <= start.depth && d <= end.depth; d++) {
      if (from - start.start(d) == start.depth - d &&
          to > start.end(d) &&
          end.end(d) - to != end.depth - d &&
          start.start(d - 1) == end.start(d - 1) &&
          start.node(d - 1).canReplace(start.index(d - 1), end.index(d - 1))) {
        return delete(start.before(d), to);
      }
    }
    delete(from, to);
  }
}

bool _isIsolated(ResolvedPos pos, int below) {
  for (var d = pos.depth; d > below; d--) {
    if (pos.node(d).type.spec.isolating) return true;
  }
  return false;
}

/// The position before all nodes that a position is at the start of.
int _leaveStarts(ResolvedPos at) {
  var pos = at.pos;
  for (var d = at.depth; d > 0 && pos == at.start(d); d--) {
    pos = at.before(d);
  }
  return pos;
}

Fragment _closeFragment(
  Fragment fragment,
  int depth,
  int oldOpen,
  int newOpen,
  Node? parent,
) {
  if (depth < oldOpen) {
    final first = fragment.firstChild!;
    final inner = _closeFragment(
      first.content,
      depth + 1,
      oldOpen,
      newOpen,
      first,
    );
    fragment = fragment.replaceChild(0, first.copy(inner));
  }
  if (depth > newOpen) {
    final match = parent!.contentMatchAt(0);
    final start = match.fillBefore(fragment)!.append(fragment);
    final end = match.matchFragment(start)!;
    fragment = start.append(end.fillBefore(Fragment.empty, toEnd: true)!);
  }
  return fragment;
}

/// The depths at which the range covers the whole content of the nodes.
List<int> _coveredDepths(ResolvedPos from, ResolvedPos to) {
  final result = <int>[];
  for (var d = min(from.depth, to.depth); d >= 0; d--) {
    final start = from.start(d);
    if (start < from.pos - (from.depth - d) ||
        to.end(d) > to.pos + (to.depth - d) ||
        from.node(d).type.spec.isolating ||
        to.node(d).type.spec.isolating) {
      break;
    }
    if (start == to.start(d) ||
        d == from.depth &&
            d == to.depth &&
            from.parent.inlineContent &&
            to.parent.inlineContent &&
            d > 0 &&
            to.start(d - 1) == start - 1) {
      result.add(d);
    }
  }
  return result;
}
