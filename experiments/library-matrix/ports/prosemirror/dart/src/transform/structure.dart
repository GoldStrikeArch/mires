import '../model/model.dart';
import 'marks.dart';
import 'transform.dart';

typedef NodeSpecifier = ({NodeType type, Attrs? attrs});

bool _canCut(Node node, int start, int end) =>
    (start == 0 || node.canReplace(start, node.childCount)) &&
    (end == node.childCount || node.canReplace(0, end));

/// The depth that the content of a range can be lifted to.
int? liftTarget(NodeRange range) {
  final content = range.parent.content.cutByIndex(
    range.startIndex,
    range.endIndex,
  );
  var contentBefore = 0;
  var contentAfter = 0;
  for (var depth = range.depth; ; depth--) {
    final node = range.from.node(depth);
    final index = range.from.index(depth) + contentBefore;
    final endIndex = range.to.indexAfter(depth) - contentAfter;
    if (depth < range.depth && node.canReplace(index, endIndex, content)) {
      return depth;
    }
    if (depth == 0 ||
        node.type.spec.isolating ||
        !_canCut(node, index, endIndex)) {
      return null;
    }
    if (index > 0) contentBefore = 1;
    if (endIndex < node.childCount) contentAfter = 1;
  }
}

/// The wrappers that let a node of `type` be put around a range, including that
/// node.
List<NodeSpecifier>? findWrapping(
  NodeRange range,
  NodeType type, [
  Attrs? attrs,
]) {
  final around = _findWrappingOutside(range, type);
  final inner = around == null ? null : _findWrappingInside(range, type);
  if (around == null || inner == null) return null;
  return [
    for (final type in around) (type: type, attrs: null),
    (type: type, attrs: attrs),
    for (final type in inner) (type: type, attrs: null),
  ];
}

List<NodeType>? _findWrappingOutside(NodeRange range, NodeType type) {
  final NodeRange(:parent, :startIndex, :endIndex) = range;
  final around = parent.contentMatchAt(startIndex).findWrapping(type);
  if (around == null) return null;
  final outer = around.firstOrNull ?? type;
  return parent.canReplaceWith(startIndex, endIndex, outer) ? around : null;
}

List<NodeType>? _findWrappingInside(NodeRange range, NodeType type) {
  final NodeRange(:parent, :startIndex, :endIndex) = range;
  final inner = parent.child(startIndex);
  final inside = type.contentMatch.findWrapping(inner.type);
  if (inside == null) return null;
  final last = inside.lastOrNull ?? type;
  final match = last.contentMatch.matchFragment(
    parent.content,
    startIndex,
    endIndex,
  );
  return match != null && match.validEnd ? inside : null;
}

/// What happens to line breaks when content moves between nodes that treat them
/// differently.
enum _LinebreakConversion {
  none,
  toNewlines,
  toNodes;

  factory _LinebreakConversion.into(NodeType type) {
    final replacement = type.schema.linebreakReplacement;
    if (replacement == null) return none;
    final supported = type.contentMatch.matchType(replacement) != null;
    return switch (type.whitespace) {
      Whitespace.pre when !supported => toNewlines,
      Whitespace.normal when supported => toNodes,
      _ => none,
    };
  }
}

bool _canChangeType(Node doc, int pos, NodeType type) {
  final at = doc.resolve(pos);
  final index = at.index();
  return at.parent.canReplaceWith(index, index + 1, type);
}

extension on List<NodeSpecifier?> {
  NodeSpecifier? maybeAt(int index) => index < length ? this[index] : null;
}

/// Whether the node at `pos` can be split `depth` levels up. `typesAfter`
/// overrides the types after the split, the outermost first.
bool canSplit(
  Node doc,
  int pos, [
  int depth = 1,
  List<NodeSpecifier?> typesAfter = const [],
]) {
  final at = doc.resolve(pos);
  final base = at.depth - depth;
  final parent = at.parent;
  final innerType = typesAfter.lastOrNull?.type ?? parent.type;
  if (base < 0 ||
      parent.type.spec.isolating ||
      !parent.canReplace(at.index(), parent.childCount) ||
      !innerType.validContent(
        parent.content.cutByIndex(at.index(), parent.childCount),
      )) {
    return false;
  }
  for (var d = at.depth - 1, i = depth - 2; d > base; d--, i--) {
    final node = at.node(d);
    final index = at.index(d);
    if (node.type.spec.isolating) return false;
    var rest = node.content.cutByIndex(index, node.childCount);
    if (typesAfter.maybeAt(i + 1) case (:final type, :final attrs)) {
      rest = rest.replaceChild(0, type.create(attrs: attrs));
    }
    final after = typesAfter.maybeAt(i)?.type ?? node.type;
    if (!node.canReplace(index + 1, node.childCount) ||
        !after.validContent(rest)) {
      return false;
    }
  }
  final index = at.indexAfter(base);
  final baseType = typesAfter.maybeAt(0)?.type ?? at.node(base + 1).type;
  return at.node(base).canReplaceWith(index, index, baseType);
}

bool canJoin(Node doc, int pos) {
  final at = doc.resolve(pos);
  final index = at.index();
  return _joinable(at.nodeBefore, at.nodeAfter) &&
      at.parent.canReplace(index, index + 1);
}

bool _canAppendWithSubstitutedLinebreaks(Node a, Node b) {
  final schema = a.type.schema;
  ContentMatch? match = a.contentMatchAt(a.childCount);
  for (final child in b.content.content) {
    final isLinebreak = identical(child.type, schema.linebreakReplacement);
    match = match!.matchType(isLinebreak ? schema.textType : child.type);
    if (match == null || !a.type.allowsMarks(child.marks)) return false;
  }
  return match!.validEnd;
}

bool _joinable(Node? a, Node? b) =>
    a != null &&
    b != null &&
    !a.isLeaf &&
    _canAppendWithSubstitutedLinebreaks(a, b);

/// The nearest position at or above `pos` where two blocks that are not
/// textblocks can be joined. With `dir` below zero it looks before the
/// ancestors, else after them.
int? joinPoint(Node doc, int pos, [int dir = -1]) {
  final at = doc.resolve(pos);
  for (var d = at.depth; ; d--) {
    final node = at.node(d);
    var index = at.index(d);
    final Node? before, after;
    if (d == at.depth) {
      before = at.nodeBefore;
      after = at.nodeAfter;
    } else if (dir > 0) {
      before = at.node(d + 1);
      after = node.maybeChild(++index);
    } else {
      before = node.maybeChild(index - 1);
      after = at.node(d + 1);
    }
    if (before != null &&
        !before.isTextblock &&
        _joinable(before, after) &&
        node.canReplace(index, index + 1)) {
      return pos;
    }
    if (d == 0) return null;
    pos = dir < 0 ? at.before(d) : at.after(d);
  }
}

/// A position near `pos` where a node of `type` can be inserted, searching
/// upwards at the edge of parents.
int? insertPoint(Node doc, int pos, NodeType type) {
  final at = doc.resolve(pos);
  if (at.parent.canReplaceWith(at.index(), at.index(), type)) return pos;
  if (at.parentOffset == 0) {
    for (var d = at.depth - 1; d >= 0; d--) {
      final index = at.index(d);
      if (at.node(d).canReplaceWith(index, index, type)) {
        return at.before(d + 1);
      }
      if (index > 0) return null;
    }
  }
  if (at.parentOffset == at.parent.content.size) {
    for (var d = at.depth - 1; d >= 0; d--) {
      final index = at.indexAfter(d);
      if (at.node(d).canReplaceWith(index, index, type)) {
        return at.after(d + 1);
      }
      if (index < at.node(d).childCount) return null;
    }
  }
  return null;
}

/// Where a dropped slice goes: the closest position around `pos` that accepts
/// it, if necessary wrapped.
int? dropPoint(Node doc, int pos, Slice slice) {
  final at = doc.resolve(pos);
  if (slice.content.size == 0) return pos;
  var content = slice.content;
  for (var i = 0; i < slice.openStart; i++) {
    content = content.firstChild!.content;
  }
  bool fits(Node parent, int index, {required bool wrapping}) {
    if (!wrapping) return parent.canReplace(index, index, content);
    final wrapper = parent
        .contentMatchAt(index)
        .findWrapping(content.firstChild!.type)
        ?.firstOrNull;
    return wrapper != null && parent.canReplaceWith(index, index, wrapper);
  }

  for (final wrapping in [
    false,
    if (slice.openStart == 0 && slice.size > 0) true,
  ]) {
    for (var d = at.depth; d >= 0; d--) {
      final nearest = d == at.depth
          ? 0
          : at.pos * 2 <= at.start(d + 1) + at.end(d + 1)
          ? -1
          : 1;
      for (final bias in nearest == 0 ? const [0] : [nearest, -nearest]) {
        final index = at.index(d) + (bias > 0 ? 1 : 0);
        if (fits(at.node(d), index, wrapping: wrapping)) {
          return switch (bias) {
            0 => at.pos,
            < 0 => at.before(d + 1),
            _ => at.after(d + 1),
          };
        }
      }
    }
  }
  return null;
}

extension Structure on Transform {
  /// Moves the content of a range out of its parents up to depth `target`,
  /// splitting them where needed.
  void lift(NodeRange range, int target) {
    final NodeRange(:from, :to, :depth) = range;
    final gapStart = range.start;
    final gapEnd = range.end;
    var start = gapStart;
    var end = gapEnd;

    var before = Fragment.empty;
    var openStart = 0;
    for (var d = depth; d > target; d--) {
      if (openStart > 0 || from.index(d) > 0) {
        before = Fragment.of(from.node(d).copy(before));
        openStart++;
      } else {
        start--;
      }
    }
    var after = Fragment.empty;
    var openEnd = 0;
    for (var d = depth; d > target; d--) {
      if (openEnd > 0 || to.after(d + 1) < to.end(d)) {
        after = Fragment.of(to.node(d).copy(after));
        openEnd++;
      } else {
        end++;
      }
    }
    step(
      ReplaceAroundStep(
        start,
        end,
        gapStart,
        gapEnd,
        Slice(before.append(after), openStart, openEnd),
        before.size - openStart,
        structure: true,
      ),
    );
  }

  void wrap(NodeRange range, List<NodeSpecifier> wrappers) {
    var content = Fragment.empty;
    for (final (:type, :attrs) in wrappers.reversed) {
      if (content.size > 0) {
        final match = type.contentMatch.matchFragment(content);
        if (match == null || !match.validEnd) {
          throw const ProseMirrorException(
            'Wrapper type given to Transform.wrap does not form valid content '
            'of its parent wrapper',
          );
        }
      }
      content = Fragment.of(type.create(attrs: attrs, content: content));
    }
    final NodeRange(:start, :end) = range;
    step(
      ReplaceAroundStep(
        start,
        end,
        start,
        end,
        Slice.closed(content),
        wrappers.length,
        structure: true,
      ),
    );
  }

  /// Changes the textblocks in a range to another type of textblock.
  void setBlockType(int from, int to, NodeType type, [Attrs? attrs]) {
    if (!type.isTextblock) {
      throw const ProseMirrorException(
        'Type given to setBlockType should be a textblock',
      );
    }
    final mapFrom = steps.length;
    doc.nodesBetween(from, to, (node, pos, _) {
      final changes =
          node.isTextblock &&
          !node.hasMarkup(type, attrs) &&
          _canChangeType(doc, mapping.slice(mapFrom).map(pos), type);
      if (changes) _changeBlockType(node, pos, type, attrs, mapFrom);
      return !changes;
    });
  }

  void _changeBlockType(
    Node node,
    int pos,
    NodeType type,
    Attrs? attrs,
    int mapFrom,
  ) {
    final conversion = _LinebreakConversion.into(type);
    if (conversion == .toNewlines) _replaceLinebreaks(node, pos, mapFrom);
    clearIncompatible(
      mapping.slice(mapFrom).map(pos),
      type,
      clearNewlines: conversion == .none,
    );
    final current = mapping.slice(mapFrom);
    _replaceMarkup(
      current.map(pos),
      current.map(pos + node.nodeSize),
      type.create(attrs: attrs, marks: node.marks),
    );
    if (conversion == .toNodes) _replaceNewlines(node, pos, mapFrom);
  }

  /// Puts the content between two positions in `updated`, instead of in the
  /// node that it is in.
  void _replaceMarkup(int from, int to, Node updated) => step(
    ReplaceAroundStep(
      from,
      to,
      from + 1,
      to - 1,
      Slice.closed(Fragment.of(updated)),
      1,
      structure: true,
    ),
  );

  void _replaceNewlines(Node node, int pos, int mapFrom) {
    node.forEach((child, offset) {
      if (child is! TextNode) return;
      for (final newline in _newlineCharacter.allMatches(child.text)) {
        final at = pos + 1 + offset + newline.start;
        final start = mapping.slice(mapFrom).map(at);
        final linebreak = node.type.schema.linebreakReplacement!;
        replaceWith(start, start + 1, linebreak.create());
      }
    });
  }

  void _replaceLinebreaks(Node node, int pos, int mapFrom) {
    final schema = node.type.schema;
    node.forEach((child, offset) {
      if (!identical(child.type, schema.linebreakReplacement)) return;
      final start = mapping.slice(mapFrom).map(pos + 1 + offset);
      replaceWith(start, start + 1, schema.text('\n'));
    });
  }

  /// Changes the type, attributes and marks of the node at `pos`.
  void setNodeMarkup(int pos, NodeType type, [Attrs? attrs]) {
    final node = doc.nodeAt(pos);
    if (node == null) {
      throw const ProseMirrorException('No node at given position');
    }
    final updated = type.create(attrs: attrs, marks: node.marks);
    final end = pos + node.nodeSize;
    if (node.isLeaf) return replaceWith(pos, end, updated);
    if (!type.validContent(node.content)) {
      throw ProseMirrorException('Invalid content for node type ${type.name}');
    }
    _replaceMarkup(pos, end, updated);
  }

  void split(
    int pos, [
    int depth = 1,
    List<NodeSpecifier?> typesAfter = const [],
  ]) {
    final at = doc.resolve(pos);
    var before = Fragment.empty;
    var after = Fragment.empty;
    for (var i = depth - 1; i >= 0; i--) {
      final node = at.node(at.depth - depth + 1 + i);
      before = Fragment.of(node.copy(before));
      after = Fragment.of(switch (typesAfter.maybeAt(i)) {
        null => node.copy(after),
        (:final type, :final attrs) => type.create(
          attrs: attrs,
          content: after,
        ),
      });
    }
    final slice = Slice(before.append(after), depth, depth);
    step(ReplaceStep(pos, pos, slice, structure: true));
  }

  /// Joins the blocks around `pos`, `depth` levels deep.
  void join(int pos, [int depth = 1]) {
    final before = doc.resolve(pos - depth);
    final beforeType = before.parent.type;
    final conversion = beforeType.inlineContent
        ? _LinebreakConversion.into(beforeType)
        : _LinebreakConversion.none;
    final mapFrom = steps.length;
    if (conversion == .toNewlines) {
      final after = doc.resolve(pos + depth);
      _replaceLinebreaks(after.parent, after.before(), mapFrom);
    }
    if (beforeType.inlineContent) {
      clearIncompatible(
        pos + depth - 1,
        beforeType,
        start: before.parent.contentMatchAt(before.index()),
        clearNewlines: conversion == .none,
      );
    }
    final current = mapping.slice(mapFrom);
    final start = current.map(pos - depth);
    final end = current.map(pos + depth, -1);
    step(ReplaceStep(start, end, Slice.empty, structure: true));
    if (conversion == .toNodes) {
      final full = doc.resolve(start);
      _replaceNewlines(full.parent, full.before(), steps.length);
    }
  }
}

final _newlineCharacter = RegExp(r'[\r\n]');
