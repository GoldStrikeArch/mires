import 'dart:math';

import '../model/model.dart';
import 'step.dart';

/// The step that replaces a range by the parts of `slice` that fit there, or
/// null if nothing changes.
Step? replaceStep(Node doc, int from, int to, Slice slice) {
  if (from == to && slice.size == 0) return null;
  final start = doc.resolve(from);
  final end = doc.resolve(to);
  if (fitsTrivially(start, end, slice)) return ReplaceStep(from, to, slice);
  return _Fitter(start, end, slice).fit();
}

bool fitsTrivially(ResolvedPos from, ResolvedPos to, Slice slice) =>
    slice.openStart == 0 &&
    slice.openEnd == 0 &&
    from.start() == to.start() &&
    from.parent.canReplace(from.index(), to.index(), slice.content);

/// An open node on the edge that content is placed at, and what it accepts
/// next.
final class _FrontierNode {
  final NodeType type;
  ContentMatch match;

  _FrontierNode(this.type, this.match);
}

/// A place in the frontier for the content at `sliceDepth`, after `inject` or
/// inside `wrap`.
typedef _Fittable = ({
  int sliceDepth,
  int frontierDepth,
  Node? parent,
  Fragment? inject,
  List<NodeType> wrap,
});

typedef _CloseLevel = ({int depth, Fragment fit, ResolvedPos move});

/// Places the content of a slice into the gap between two positions. The
/// content of each node that is open on the left can be placed on its own:
/// `_frontier` holds the open nodes at the end of what has been `_placed`,
/// starting with the ancestors of `_from`, and is at last joined to `_to`. What
/// does not fit yet stays in `_unplaced`; there, more nodes are opened, or
/// dropped if that does not help.
final class _Fitter {
  final ResolvedPos _from;
  final ResolvedPos _to;
  Slice _unplaced;
  final List<_FrontierNode> _frontier = [];
  Fragment _placed = Fragment.empty;

  _Fitter(this._from, this._to, this._unplaced) {
    for (var i = 0; i <= _from.depth; i++) {
      final node = _from.node(i);
      final match = node.contentMatchAt(_from.indexAfter(i));
      _frontier.add(_FrontierNode(node.type, match));
    }
    for (var i = _from.depth; i > 0; i--) {
      _placed = Fragment.of(_from.node(i).copy(_placed));
    }
  }

  int get _depth => _frontier.length - 1;

  Step? fit() {
    while (_unplaced.size > 0) {
      final fit = _findFittable();
      if (fit != null) {
        _placeNodes(fit);
      } else if (!_openMore()) {
        _dropNode();
      }
    }
    // Inline content after both the frontier and `_to` has to move into the
    // frontier's textblock. The step is then a ReplaceAroundStep, and the
    // fitting goes on to the end of the textblock around `_to`.
    final moveInline = _mustMoveInline();
    final placedSize = _placed.size - _depth - _from.depth;
    final end = _close(
      moveInline == null ? _to : _from.doc.resolve(moveInline),
    );
    if (end == null) return null;

    var content = _placed;
    var openStart = _from.depth;
    var openEnd = end.depth;
    while (openStart > 0 && openEnd > 0 && content.childCount == 1) {
      content = content.firstChild!.content;
      openStart--;
      openEnd--;
    }
    final slice = Slice(content, openStart, openEnd);
    if (moveInline != null) {
      return ReplaceAroundStep(
        _from.pos,
        moveInline,
        _to.pos,
        _to.end(),
        slice,
        placedSize,
      );
    }
    return slice.size > 0 || _from.pos != _to.pos
        ? ReplaceStep(_from.pos, end.pos, slice)
        : null;
  }

  /// The depth of the slice up to which nodes can be opened without breaking an
  /// isolating one.
  int _unisolatedDepth() {
    var current = _unplaced.content;
    var openEnd = _unplaced.openEnd;
    for (var depth = 0; depth < _unplaced.openStart; depth++) {
      final node = current.firstChild!;
      if (current.childCount > 1) openEnd = 0;
      if (node.type.spec.isolating && openEnd <= depth) return depth;
      current = node.content;
    }
    return _unplaced.openStart;
  }

  // Wrapping is only tried when there is no place without it.
  _Fittable? _findFittable() =>
      _findPlace(_unisolatedDepth(), wrapping: false) ??
      _findPlace(_unplaced.openStart, wrapping: true);

  _Fittable? _findPlace(int startDepth, {required bool wrapping}) {
    for (var sliceDepth = startDepth; sliceDepth >= 0; sliceDepth--) {
      final parent = sliceDepth > 0
          ? _contentAt(_unplaced.content, sliceDepth - 1).firstChild
          : null;
      final first = (parent?.content ?? _unplaced.content).firstChild;
      for (var depth = _depth; depth >= 0; depth--) {
        final _FrontierNode(:type, :match) = _frontier[depth];
        _Fittable place({Fragment? inject, List<NodeType> wrap = const []}) => (
          sliceDepth: sliceDepth,
          frontierDepth: depth,
          parent: parent,
          inject: inject,
          wrap: wrap,
        );
        if (wrapping) {
          final wrap = first == null ? null : match.findWrapping(first.type);
          if (wrap != null) return place(wrap: wrap);
        } else if (first != null) {
          if (match.matchType(first.type) != null) return place();
          final inject = match.fillBefore(Fragment.of(first));
          if (inject != null) return place(inject: inject);
        } else if (parent != null && type.compatibleContent(parent.type)) {
          return place();
        }
        // The parent itself would fit here, so its content does not belong
        // further up.
        if (parent != null && match.matchType(parent.type) != null) break;
      }
    }
    return null;
  }

  bool _openMore() {
    final Slice(:content, :openStart, :openEnd) = _unplaced;
    if (_openDepth(content, (inner) => inner.firstChild) <= openStart) {
      return false;
    }
    final opensEnd =
        _unplaced.size > 1 &&
        _openDepth(content, (inner) => inner.lastChild) > openEnd;
    _unplaced = Slice(content, openStart + 1, openEnd + (opensEnd ? 1 : 0));
    return true;
  }

  void _dropNode() {
    final Slice(:content, :openStart, :openEnd) = _unplaced;
    final inner = _contentAt(content, openStart);
    if (inner.childCount <= 1 && openStart > 0) {
      final openAtEnd = content.size - openStart <= openStart + inner.size;
      final depth = openStart - 1;
      _unplaced = Slice(
        _dropFromFragment(content, depth, 1),
        depth,
        openAtEnd ? depth : openEnd,
      );
    } else {
      _unplaced = Slice(
        _dropFromFragment(content, openStart, 1),
        openStart,
        openEnd,
      );
    }
  }

  void _placeNodes(_Fittable fit) {
    final (:sliceDepth, :frontierDepth, :parent, :inject, :wrap) = fit;
    while (_depth > frontierDepth) {
      _closeFrontierNode();
    }
    wrap.forEach(_openFrontierNode);

    final slice = _unplaced;
    final fragment = parent?.content ?? slice.content;
    final openStart = slice.openStart - sliceDepth;
    final target = _frontier[frontierDepth];
    final added = <Node>[];
    if (inject != null) {
      added.addAll(inject.content);
      target.match = target.match.matchFragment(inject)!;
    }
    // How many nodes stay open at the end of the fragment: zero for the parent
    // only, less for nothing.
    var openEndCount =
        fragment.size + sliceDepth - (slice.content.size - slice.openEnd);
    var taken = 0;
    while (taken < fragment.childCount) {
      final next = fragment.child(taken);
      final match = target.match.matchType(next.type);
      if (match == null) break;
      taken++;
      // Drop empty open nodes.
      if (taken > 1 || openStart == 0 || next.content.size > 0) {
        target.match = match;
        added.add(
          _closeNodeStart(
            next.withMarks(target.type.allowedMarks(next.marks)),
            taken == 1 ? openStart : 0,
            taken == fragment.childCount ? openEndCount : -1,
          ),
        );
      }
    }
    final toEnd = taken == fragment.childCount;
    if (!toEnd) openEndCount = -1;
    _placed = _addToFragment(_placed, frontierDepth, Fragment.from(added));

    // A node that was moved as a whole and is not open closes its frontier
    // node.
    if (toEnd &&
        openEndCount < 0 &&
        parent != null &&
        identical(parent.type, _frontier.last.type) &&
        _frontier.length > 1) {
      _closeFrontierNode();
    }
    var open = added.lastOrNull;
    for (var i = 0; i < openEndCount && open != null; i++) {
      final match = open.contentMatchAt(open.childCount);
      _frontier.add(_FrontierNode(open.type, match));
      open = open.lastChild;
    }

    if (!toEnd) {
      final rest = _dropFromFragment(slice.content, sliceDepth, taken);
      _unplaced = Slice(rest, sliceDepth, slice.openEnd);
    } else if (sliceDepth == 0) {
      _unplaced = Slice.empty;
    } else {
      final depth = sliceDepth - 1;
      final rest = _dropFromFragment(slice.content, depth, 1);
      _unplaced = Slice(rest, depth, openEndCount < 0 ? slice.openEnd : depth);
    }
  }

  /// Where the inline content after `_to` ends, if it has to move into the
  /// frontier's textblock.
  int? _mustMoveInline() {
    if (!_to.parent.isTextblock) return null;
    final top = _frontier.last;
    if (!top.type.isTextblock ||
        _contentAfterFits(_to, _to.depth, top, after: false) == null ||
        _to.depth == _depth && _findCloseLevel(_to)?.depth == _depth) {
      return null;
    }
    var depth = _to.depth;
    var after = _to.after(depth);
    while (depth > 1 && after == _to.end(--depth)) {
      after++;
    }
    return after;
  }

  _CloseLevel? _findCloseLevel(ResolvedPos to) {
    for (var i = min(_depth, to.depth); i >= 0; i--) {
      final dropInner =
          i < to.depth && to.end(i + 1) == to.pos + (to.depth - (i + 1));
      final fit = _contentAfterFits(to, i, _frontier[i], after: dropInner);
      if (fit != null && _closesAbove(to, i)) {
        final move = dropInner ? to.doc.resolve(to.after(i + 1)) : to;
        return (depth: i, fit: fit, move: move);
      }
    }
    return null;
  }

  /// Whether the open nodes above `depth` can end after `to` as they are.
  bool _closesAbove(ResolvedPos to, int depth) {
    for (var d = depth - 1; d >= 0; d--) {
      final fit = _contentAfterFits(to, d, _frontier[d], after: true);
      if (fit == null || fit.childCount > 0) return false;
    }
    return true;
  }

  ResolvedPos? _close(ResolvedPos to) {
    final level = _findCloseLevel(to);
    if (level == null) return null;
    final (:depth, :fit, :move) = level;
    while (_depth > depth) {
      _closeFrontierNode();
    }
    if (fit.childCount > 0) _placed = _addToFragment(_placed, depth, fit);
    for (var d = depth + 1; d <= move.depth; d++) {
      final node = move.node(d);
      final added = node.type.contentMatch.fillBefore(
        node.content,
        toEnd: true,
        startIndex: move.index(d),
      )!;
      _openFrontierNode(node.type, node.attrs, added);
    }
    return move;
  }

  void _openFrontierNode(NodeType type, [Attrs? attrs, Fragment? content]) {
    final top = _frontier.last;
    // While closing there may be no match, as the fitted content was not
    // counted; nothing reads it then.
    top.match = top.match.matchType(type) ?? top.match;
    final node = type.create(attrs: attrs, content: content);
    _placed = _addToFragment(_placed, _depth, Fragment.of(node));
    _frontier.add(_FrontierNode(type, type.contentMatch));
  }

  void _closeFrontierNode() {
    final open = _frontier.removeLast();
    final added = open.match.fillBefore(Fragment.empty, toEnd: true)!;
    if (added.childCount > 0) {
      _placed = _addToFragment(_placed, _frontier.length, added);
    }
  }
}

Fragment _dropFromFragment(Fragment fragment, int depth, int count) {
  if (depth == 0) return fragment.cutByIndex(count, fragment.childCount);
  final first = fragment.firstChild!;
  final inner = _dropFromFragment(first.content, depth - 1, count);
  return fragment.replaceChild(0, first.copy(inner));
}

Fragment _addToFragment(Fragment fragment, int depth, Fragment content) {
  if (depth == 0) return fragment.append(content);
  final last = fragment.lastChild!;
  final inner = _addToFragment(last.content, depth - 1, content);
  return fragment.replaceChild(fragment.childCount - 1, last.copy(inner));
}

Fragment _contentAt(Fragment fragment, int depth) {
  for (var i = 0; i < depth; i++) {
    fragment = fragment.firstChild!.content;
  }
  return fragment;
}

/// Fills in what is missing before the content of the nodes that are open at
/// the start.
Node _closeNodeStart(Node node, int openStart, int openEnd) {
  if (openStart <= 0) return node;
  var fragment = node.content;
  if (openStart > 1) {
    final inner = _closeNodeStart(
      fragment.firstChild!,
      openStart - 1,
      fragment.childCount == 1 ? openEnd - 1 : 0,
    );
    fragment = fragment.replaceChild(0, inner);
  }
  final start = node.type.contentMatch;
  fragment = start.fillBefore(fragment)!.append(fragment);
  if (openEnd <= 0) {
    final end = start.matchFragment(fragment)!;
    fragment = fragment.append(end.fillBefore(Fragment.empty, toEnd: true)!);
  }
  return node.copy(fragment);
}

/// What to add to an open node so that the content of `to` at `depth` can
/// follow, or with `after` only what comes after the child that `to` is in.
Fragment? _contentAfterFits(
  ResolvedPos to,
  int depth,
  _FrontierNode open, {
  required bool after,
}) {
  final node = to.node(depth);
  final index = after ? to.indexAfter(depth) : to.index(depth);
  if (index == node.childCount && !open.type.compatibleContent(node.type)) {
    return null;
  }
  final fit = open.match.fillBefore(
    node.content,
    toEnd: true,
    startIndex: index,
  );
  if (fit == null) return null;
  for (var i = index; i < node.childCount; i++) {
    if (!open.type.allowsMarks(node.child(i).marks)) return null;
  }
  return fit;
}

/// How many nodes can be opened along one side of a fragment.
int _openDepth(Fragment fragment, Node? Function(Fragment) side) {
  var count = 0;
  var node = side(fragment);
  while (node != null && !node.isAtom) {
    node = side(node.content);
    count++;
  }
  return count;
}
