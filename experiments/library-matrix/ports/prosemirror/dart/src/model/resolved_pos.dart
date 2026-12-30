import 'errors.dart';
import 'mark.dart';
import 'node.dart';

/// An ancestor of a position, the index of the child it points at, and where
/// that child starts.
final class _PathStep {
  final Node node;
  final int index;
  final int offset;

  _PathStep(this.node, this.index, this.offset);
}

/// A position with the nodes around it.
final class ResolvedPos {
  final int pos;
  final List<_PathStep> _path;
  final int parentOffset;
  final int depth;

  ResolvedPos._(this.pos, this._path, this.parentOffset)
    : depth = _path.length - 1;

  factory ResolvedPos.resolve(Node doc, int pos) {
    if (pos < 0 || pos > doc.content.size) {
      throw ProseMirrorException('Position $pos out of range');
    }
    final path = <_PathStep>[];
    var start = 0;
    var parentOffset = pos;
    for (var node = doc; ;) {
      final (:index, :offset) = node.content.findIndex(parentOffset);
      final rest = parentOffset - offset;
      path.add(_PathStep(node, index, start + offset));
      if (rest == 0) break;
      node = node.child(index);
      if (node is TextNode) break;
      parentOffset = rest - 1;
      start += offset + 1;
    }
    return ResolvedPos._(pos, path, parentOffset);
  }

  factory ResolvedPos.resolveCached(Node doc, int pos) =>
      (_resolveCache[doc] ??= _ResolveCache()).resolve(doc, pos);

  Node get parent => _path[depth].node;
  Node get doc => _path.first.node;

  Node node(int depth) => _path[depth].node;

  int index([int? depth]) => _path[depth ?? this.depth].index;

  int indexAfter([int? depth]) {
    final atEnd = (depth ?? this.depth) == this.depth && textOffset == 0;
    return index(depth) + (atEnd ? 0 : 1);
  }

  int start([int? depth]) => switch (depth ?? this.depth) {
    0 => 0,
    final depth => _path[depth - 1].offset + 1,
  };

  int end([int? depth]) =>
      start(depth) + node(depth ?? this.depth).content.size;

  int before([int? ancestor]) {
    final depth = ancestor ?? this.depth;
    if (depth == 0) {
      throw const ProseMirrorException(
        'There is no position before the top-level node',
      );
    }
    return depth == this.depth + 1 ? pos : _path[depth - 1].offset;
  }

  int after([int? ancestor]) {
    final depth = ancestor ?? this.depth;
    if (depth == 0) {
      throw const ProseMirrorException(
        'There is no position after the top-level node',
      );
    }
    return depth == this.depth + 1
        ? pos
        : _path[depth - 1].offset + _path[depth].node.nodeSize;
  }

  int get textOffset => pos - _path[depth].offset;

  Node? get nodeAfter {
    final child = parent.maybeChild(index());
    final offset = textOffset;
    return offset > 0 ? child?.cut(offset, child.nodeSize) : child;
  }

  Node? get nodeBefore {
    final offset = textOffset;
    return offset > 0
        ? parent.child(index()).cut(0, offset)
        : parent.maybeChild(index() - 1);
  }

  /// The marks that text typed here gets.
  List<Mark> get marks {
    final index = this.index();
    if (parent.content.size == 0) return Mark.none;
    if (textOffset > 0) return parent.child(index).marks;
    final before = parent.maybeChild(index - 1);
    final after = parent.maybeChild(index);
    final main = before ?? after!;
    final other = before == null ? null : after;
    var marks = main.marks;
    for (final mark in main.marks) {
      final ends = other == null || !mark.isInSet(other.marks);
      if (!mark.type.spec.inclusive && ends) marks = mark.removeFromSet(marks);
    }
    return marks;
  }

  int sharedDepth(int pos) {
    for (var depth = this.depth; depth > 0; depth--) {
      if (start(depth) <= pos && end(depth) >= pos) return depth;
    }
    return 0;
  }

  /// The range of siblings around this position and `other`, in the closest
  /// ancestor that `accept` allows. As upstream, `accept` only counts when the
  /// positions are in order.
  NodeRange? blockRange(ResolvedPos other, [bool Function(Node)? accept]) {
    if (other.pos < pos) return other.blockRange(this);
    final inside = parent.inlineContent || pos == other.pos;
    for (var d = depth - (inside ? 1 : 0); d >= 0; d--) {
      if (other.pos <= end(d) && (accept == null || accept(node(d)))) {
        return NodeRange(this, other, d);
      }
    }
    return null;
  }

  @override
  String toString() {
    final names = [
      for (var d = 1; d <= depth; d++) '${node(d).type.name}_${index(d - 1)}',
    ];
    return '${names.join('/')}:$parentOffset';
  }
}

/// The last positions that were resolved in a document.
final class _ResolveCache {
  static const _capacity = 12;

  final List<ResolvedPos> _entries = [];
  int _oldest = 0;

  ResolvedPos resolve(Node doc, int pos) {
    for (final entry in _entries) {
      if (entry.pos == pos) return entry;
    }
    final result = ResolvedPos.resolve(doc, pos);
    if (_entries.length < _capacity) {
      _entries.add(result);
    } else {
      _entries[_oldest] = result;
    }
    _oldest = (_oldest + 1) % _capacity;
    return result;
  }
}

final _resolveCache = Expando<_ResolveCache>();

/// A flat range of siblings between two positions, at a depth that both share.
final class NodeRange {
  final ResolvedPos from;
  final ResolvedPos to;
  final int depth;

  NodeRange(this.from, this.to, this.depth);

  int get start => from.before(depth + 1);
  int get end => to.after(depth + 1);
  Node get parent => from.node(depth);
  int get startIndex => from.index(depth);
  int get endIndex => to.indexAfter(depth);
}
