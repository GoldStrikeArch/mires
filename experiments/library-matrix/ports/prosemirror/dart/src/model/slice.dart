import 'errors.dart';
import 'fragment.dart';
import 'json.dart';
import 'node.dart';
import 'schema.dart';

/// A piece cut out of a document. The nodes on its edges are open to the given
/// depths.
final class Slice {
  final Fragment content;
  final int openStart;
  final int openEnd;

  Slice(this.content, this.openStart, this.openEnd);

  Slice.closed(Fragment content) : this(content, 0, 0);

  static final empty = Slice.closed(Fragment.empty);

  /// The slice of `fragment` that is as open as possible on both sides.
  factory Slice.maxOpen(Fragment fragment) {
    int count(Node? Function(Fragment) side) {
      var count = 0;
      var node = side(fragment);
      while (node != null && !node.isLeaf) {
        node = side(node.content);
        count++;
      }
      return count;
    }

    return Slice(
      fragment,
      count((content) => content.firstChild),
      count((content) => content.lastChild),
    );
  }

  factory Slice.fromJson(Schema schema, Json? json) {
    int openDepth(Json? json) => switch (json) {
      null => 0,
      JsonNumber(:final value) => value,
      _ => throw const ProseMirrorException('Invalid input for Slice.fromJSON'),
    };
    return switch (json) {
      null || JsonNull() => empty,
      JsonObject() => Slice(
        Fragment.fromJson(schema, json['content']),
        openDepth(json['openStart']),
        openDepth(json['openEnd']),
      ),
      _ => throw const ProseMirrorException('Invalid input for Slice.fromJSON'),
    };
  }

  int get size => content.size - openStart - openEnd;

  Slice? insertAt(int pos, Fragment fragment) {
    final inserted = _insertInto(
      content,
      pos + openStart,
      fragment,
      openStart + 1,
      openEnd + 1,
      null,
    );
    return inserted == null ? null : Slice(inserted, openStart, openEnd);
  }

  Slice removeBetween(int from, int to) => Slice(
    _removeRange(content, from + openStart, to + openStart),
    openStart,
    openEnd,
  );

  bool eq(Slice other) =>
      content.eq(other.content) &&
      openStart == other.openStart &&
      openEnd == other.openEnd;

  @override
  String toString() => '$content($openStart,$openEnd)';

  Json toJson() => content.size == 0
      ? const JsonNull()
      : JsonObject({
          'content': content.toJson(),
          if (openStart > 0) 'openStart': JsonNumber(openStart),
          if (openEnd > 0) 'openEnd': JsonNumber(openEnd),
        });
}

Fragment _removeRange(Fragment content, int from, int to) {
  final (:index, :offset) = content.findIndex(from);
  final child = content.maybeChild(index);
  final (index: indexTo, offset: offsetTo) = content.findIndex(to);
  if (child == null || offset == from || child is TextNode) {
    if (offsetTo != to && content.child(indexTo) is! TextNode) {
      throw const ProseMirrorException('Removing non-flat range');
    }
    return content.cut(0, from).append(content.cut(to));
  }
  if (index != indexTo) {
    throw const ProseMirrorException('Removing non-flat range');
  }
  final start = offset + 1;
  final inner = _removeRange(child.content, from - start, to - start);
  return content.replaceChild(index, child.copy(inner));
}

Fragment? _insertInto(
  Fragment content,
  int distance,
  Fragment insert,
  int openStart,
  int openEnd,
  Node? parent,
) {
  final (:index, :offset) = content.findIndex(distance);
  final child = content.maybeChild(index);
  if (child == null || offset == distance || child is TextNode) {
    if (parent != null &&
        openStart <= 0 &&
        openEnd <= 0 &&
        !parent.canReplace(index, index, insert)) {
      return null;
    }
    return content
        .cut(0, distance)
        .append(insert)
        .append(content.cut(distance));
  }
  final inner = _insertInto(
    child.content,
    distance - offset - 1,
    insert,
    index == 0 ? openStart - 1 : 0,
    index == content.childCount - 1 ? openEnd - 1 : 0,
    child,
  );
  return inner == null ? null : content.replaceChild(index, child.copy(inner));
}
