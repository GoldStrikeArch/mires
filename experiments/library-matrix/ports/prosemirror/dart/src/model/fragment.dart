import 'dart:math';

import 'errors.dart';
import 'json.dart';
import 'node.dart';
import 'schema.dart';

/// Called with a node, its position and its parent; `false` skips the node's
/// children.
typedef NodeVisitor = bool Function(Node node, int pos, Node? parent);

/// The persistent list of a node's children.
final class Fragment {
  final List<Node> content;
  final int size;

  Fragment(this.content, [int? size])
    : size = size ?? content.fold(0, (sum, node) => sum + node.nodeSize);

  static final empty = Fragment(const [], 0);

  factory Fragment.of(Node node) => Fragment([node], node.nodeSize);

  /// Joins adjacent text nodes with the same marks.
  factory Fragment.from(List<Node> nodes) {
    if (nodes.isEmpty) return empty;
    List<Node>? joined;
    var size = 0;
    for (final (i, node) in nodes.indexed) {
      size += node.nodeSize;
      if (i > 0 && node is TextNode && nodes[i - 1].sameMarkup(node)) {
        joined ??= nodes.sublist(0, i);
        final last = joined.last as TextNode;
        joined.last = node.withText(last.text + node.text);
      } else {
        joined?.add(node);
      }
    }
    return Fragment(joined ?? nodes, size);
  }

  factory Fragment.fromJson(Schema schema, Json? json) => switch (json) {
    null || JsonNull() => empty,
    JsonArray(:final items) => Fragment.from([
      for (final item in items) Node.fromJson(schema, item),
    ]),
    _ => throw const ProseMirrorException(
      'Invalid input for Fragment.fromJSON',
    ),
  };

  Node? get firstChild => content.firstOrNull;
  Node? get lastChild => content.lastOrNull;
  int get childCount => content.length;

  Node child(int index) => content[index];

  Node? maybeChild(int index) =>
      index >= 0 && index < content.length ? content[index] : null;

  void nodesBetween(
    int from,
    int to,
    NodeVisitor visit, {
    int nodeStart = 0,
    Node? parent,
  }) {
    for (var i = 0, pos = 0; pos < to; i++) {
      final child = content[i];
      final end = pos + child.nodeSize;
      if (end > from &&
          visit(child, nodeStart + pos, parent) &&
          child.content.size > 0) {
        final start = pos + 1;
        child.nodesBetween(
          max(0, from - start),
          min(child.content.size, to - start),
          visit,
          nodeStart: nodeStart + start,
        );
      }
      pos = end;
    }
  }

  String textBetween(
    int from,
    int to, {
    String blockSeparator = '',
    String leafText = '',
  }) {
    final text = StringBuffer();
    var first = true;
    nodesBetween(from, to, (node, pos, _) {
      final nodeText = switch (node) {
        TextNode(:final text) => text.substring(
          max(from, pos) - pos,
          min(text.length, to - pos),
        ),
        Node(isLeaf: true) => leafText,
        _ => '',
      };
      if (node.isBlock &&
          (node.isLeaf && nodeText.isNotEmpty || node.isTextblock) &&
          blockSeparator.isNotEmpty) {
        if (first) {
          first = false;
        } else {
          text.write(blockSeparator);
        }
      }
      text.write(nodeText);
      return true;
    });
    return text.toString();
  }

  Fragment append(Fragment other) {
    if (other.size == 0) return this;
    if (size == 0) return other;
    final last = content.last;
    final first = other.content.first;
    final joined = content.toList();
    var i = 0;
    if (last is TextNode && first is TextNode && last.sameMarkup(first)) {
      joined.last = last.withText(last.text + first.text);
      i = 1;
    }
    for (; i < other.content.length; i++) {
      joined.add(other.content[i]);
    }
    return Fragment(joined, size + other.size);
  }

  Fragment cut(int from, [int? end]) {
    final to = end ?? size;
    if (from == 0 && to == size) return this;
    final result = <Node>[];
    var newSize = 0;
    if (to > from) {
      for (var i = 0, pos = 0; pos < to; i++) {
        var child = content[i];
        final end = pos + child.nodeSize;
        if (end > from) {
          if (pos < from || end > to) {
            child = child is TextNode
                ? child.cut(
                    max(0, from - pos),
                    min(child.text.length, to - pos),
                  )
                : child.cut(
                    max(0, from - pos - 1),
                    min(child.content.size, to - pos - 1),
                  );
          }
          result.add(child);
          newSize += child.nodeSize;
        }
        pos = end;
      }
    }
    return Fragment(result, newSize);
  }

  Fragment cutByIndex(int from, int to) {
    if (from == to) return empty;
    if (from == 0 && to == content.length) return this;
    return Fragment(content.sublist(from, to));
  }

  Fragment replaceChild(int index, Node node) {
    final current = content[index];
    if (identical(current, node)) return this;
    final copy = content.toList();
    copy[index] = node;
    return Fragment(copy, size + node.nodeSize - current.nodeSize);
  }

  bool eq(Fragment other) {
    if (content.length != other.content.length) return false;
    for (var i = 0; i < content.length; i++) {
      if (!content[i].eq(other.content[i])) return false;
    }
    return true;
  }

  /// The child at or after `pos`, and where it starts.
  ({int index, int offset}) findIndex(int pos) {
    if (pos == 0) return (index: 0, offset: pos);
    if (pos == size) return (index: content.length, offset: pos);
    if (pos > size || pos < 0) {
      throw ProseMirrorException('Position $pos outside of fragment ($this)');
    }
    for (var i = 0, start = 0; ; i++) {
      final end = start + content[i].nodeSize;
      if (end == pos) return (index: i + 1, offset: end);
      if (end > pos) return (index: i, offset: start);
      start = end;
    }
  }

  @override
  String toString() => '<${toStringInner()}>';

  String toStringInner() => content.join(', ');

  Json toJson() => content.isEmpty
      ? const JsonNull()
      : JsonArray([for (final node in content) node.toJson()]);
}
