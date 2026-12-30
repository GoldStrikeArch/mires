import 'errors.dart';
import 'fragment.dart';
import 'node.dart';
import 'resolved_pos.dart';
import 'slice.dart';

/// The document around `from` with everything up to `to` replaced by the slice.
Node replaceBetween(ResolvedPos from, ResolvedPos to, Slice slice) {
  if (slice.openStart > from.depth) {
    throw const ReplaceException(
      'Inserted content deeper than insertion position',
    );
  }
  if (from.depth - slice.openStart != to.depth - slice.openEnd) {
    throw const ReplaceException('Inconsistent open depths');
  }
  return _replaceOuter(from, to, slice, 0);
}

Node _replaceOuter(ResolvedPos from, ResolvedPos to, Slice slice, int depth) {
  final index = from.index(depth);
  final node = from.node(depth);
  if (index == to.index(depth) && depth < from.depth - slice.openStart) {
    final inner = _replaceOuter(from, to, slice, depth + 1);
    return node.copy(node.content.replaceChild(index, inner));
  }
  if (slice.content.size == 0) {
    return _close(node, _replaceTwoWay(from, to, depth));
  }
  if (slice.openStart == 0 &&
      slice.openEnd == 0 &&
      from.depth == depth &&
      to.depth == depth) {
    final content = from.parent.content;
    return _close(
      from.parent,
      content
          .cut(0, from.parentOffset)
          .append(slice.content)
          .append(content.cut(to.parentOffset)),
    );
  }
  final (start, end) = _prepareSliceForReplace(slice, from);
  return _close(node, _replaceThreeWay(from, start, end, to, depth));
}

void _checkJoin(Node main, Node sub) {
  if (!sub.type.compatibleContent(main.type)) {
    throw ReplaceException(
      'Cannot join ${sub.type.name} onto ${main.type.name}',
    );
  }
}

Node _joinable(ResolvedPos before, ResolvedPos after, int depth) {
  final node = before.node(depth);
  _checkJoin(node, after.node(depth));
  return node;
}

void _addNode(Node child, List<Node> target) {
  final last = target.lastOrNull;
  if (child is TextNode && last is TextNode && child.sameMarkup(last)) {
    target.last = child.withText(last.text + child.text);
  } else {
    target.add(child);
  }
}

/// Adds the children of the node at `depth` that are before `end`.
void _addBefore(ResolvedPos end, int depth, List<Node> target) {
  final node = end.node(depth);
  final endIndex = end.index(depth);
  for (var i = 0; i < endIndex; i++) {
    _addNode(node.child(i), target);
  }
  _addTextBefore(end, depth, target);
}

/// Adds the children of the node at `depth` that are after `start`, up to `end`
/// if that is given.
void _addAfter(
  ResolvedPos start,
  int depth,
  List<Node> target, [
  ResolvedPos? end,
]) {
  final node = (end ?? start).node(depth);
  var i = start.index(depth);
  if (start.depth > depth) {
    i++;
  } else if (start.textOffset > 0) {
    _addNode(start.nodeAfter!, target);
    i++;
  }
  final endIndex = end?.index(depth) ?? node.childCount;
  for (; i < endIndex; i++) {
    _addNode(node.child(i), target);
  }
  if (end != null) _addTextBefore(end, depth, target);
}

void _addTextBefore(ResolvedPos end, int depth, List<Node> target) {
  if (end.depth == depth && end.textOffset > 0) {
    _addNode(end.nodeBefore!, target);
  }
}

Node _close(Node node, Fragment content) {
  if (!node.type.validContent(content)) {
    throw ReplaceException('Invalid content for node ${node.type.name}');
  }
  return node.copy(content);
}

Fragment _replaceThreeWay(
  ResolvedPos from,
  ResolvedPos start,
  ResolvedPos end,
  ResolvedPos to,
  int depth,
) {
  final openStart = from.depth > depth
      ? _joinable(from, start, depth + 1)
      : null;
  final openEnd = to.depth > depth ? _joinable(end, to, depth + 1) : null;
  final content = <Node>[];
  _addBefore(from, depth, content);
  if (openStart != null &&
      openEnd != null &&
      start.index(depth) == end.index(depth)) {
    _checkJoin(openStart, openEnd);
    final inner = _replaceThreeWay(from, start, end, to, depth + 1);
    _addNode(_close(openStart, inner), content);
  } else {
    if (openStart != null) {
      final inner = _replaceTwoWay(from, start, depth + 1);
      _addNode(_close(openStart, inner), content);
    }
    _addAfter(start, depth, content, end);
    if (openEnd != null) {
      final inner = _replaceTwoWay(end, to, depth + 1);
      _addNode(_close(openEnd, inner), content);
    }
  }
  _addAfter(to, depth, content);
  return Fragment(content);
}

Fragment _replaceTwoWay(ResolvedPos from, ResolvedPos to, int depth) {
  final content = <Node>[];
  _addBefore(from, depth, content);
  if (from.depth > depth) {
    final node = _joinable(from, to, depth + 1);
    _addNode(_close(node, _replaceTwoWay(from, to, depth + 1)), content);
  }
  _addAfter(to, depth, content);
  return Fragment(content);
}

/// Wraps the slice in the ancestors it goes into, so that its ends resolve to
/// the same depths.
(ResolvedPos, ResolvedPos) _prepareSliceForReplace(
  Slice slice,
  ResolvedPos along,
) {
  final extra = along.depth - slice.openStart;
  var node = along.node(extra).copy(slice.content);
  for (var i = extra - 1; i >= 0; i--) {
    node = along.node(i).copy(Fragment.of(node));
  }
  return (
    node.resolveNoCache(slice.openStart + extra),
    node.resolveNoCache(node.content.size - slice.openEnd - extra),
  );
}
