import 'dart:convert';

import 'content_match.dart';
import 'errors.dart';
import 'fragment.dart';
import 'json.dart';
import 'mark.dart';
import 'replace.dart';
import 'resolved_pos.dart';
import 'schema.dart';
import 'slice.dart';

/// A node of the persistent document tree.
class Node {
  final NodeType type;
  final Attrs attrs;
  final Fragment content;
  final List<Mark> marks;

  Node(this.type, this.attrs, this.content, this.marks);

  factory Node.fromJson(Schema schema, Json? json) {
    if (json is! JsonObject) {
      throw const ProseMirrorException('Invalid input for Node.fromJSON');
    }
    final marks = switch (json['marks']) {
      null || JsonNull() => null,
      JsonArray(:final items) => [
        for (final item in items) Mark.fromJson(schema, item),
      ],
      _ => throw const ProseMirrorException(
        'Invalid mark data for Node.fromJSON',
      ),
    };
    final name = json.string('type');
    if (name == 'text') {
      final text = json.string('text');
      if (text == null) {
        throw const ProseMirrorException('Invalid text node in JSON');
      }
      return schema.text(text, marks);
    }
    final content = Fragment.fromJson(schema, json['content']);
    return schema
        .nodeType(name)
        .create(
          attrs: attrsFromJson(json['attrs']),
          content: content,
          marks: marks,
        );
  }

  int get nodeSize => isLeaf ? 1 : 2 + content.size;
  int get childCount => content.childCount;
  Node? get firstChild => content.firstChild;
  Node? get lastChild => content.lastChild;
  bool get isBlock => type.isBlock;
  bool get isTextblock => type.isTextblock;
  bool get inlineContent => type.inlineContent;
  bool get isInline => type.isInline;
  bool get isLeaf => type.isLeaf;
  bool get isAtom => type.isAtom;

  Node child(int index) => content.child(index);

  Node? maybeChild(int index) => content.maybeChild(index);

  void forEach(void Function(Node node, int offset) visit) {
    var offset = 0;
    for (final child in content.content) {
      visit(child, offset);
      offset += child.nodeSize;
    }
  }

  void nodesBetween(int from, int to, NodeVisitor visit, {int nodeStart = 0}) =>
      content.nodesBetween(from, to, visit, nodeStart: nodeStart, parent: this);

  bool eq(Node other) =>
      identical(this, other) || sameMarkup(other) && content.eq(other.content);

  bool sameMarkup(Node other) =>
      hasMarkup(other.type, other.attrs, other.marks);

  bool hasMarkup(NodeType type, [Attrs? attrs, List<Mark> marks = Mark.none]) =>
      identical(this.type, type) &&
      sameFields(this.attrs, attrs ?? type.defaultAttrs ?? const {}) &&
      Mark.sameSet(this.marks, marks);

  Node copy(Fragment content) => identical(content, this.content)
      ? this
      : Node(type, attrs, content, marks);

  Node withMarks(List<Mark> marks) =>
      identical(marks, this.marks) ? this : Node(type, attrs, content, marks);

  Node cut(int from, int to) =>
      from == 0 && to == content.size ? this : copy(content.cut(from, to));

  Slice slice(int from, int to, {bool includeParents = false}) {
    if (from == to) return Slice.empty;
    final start = resolve(from);
    final end = resolve(to);
    final depth = includeParents ? 0 : start.sharedDepth(to);
    final offset = start.start(depth);
    final content = start
        .node(depth)
        .content
        .cut(start.pos - offset, end.pos - offset);
    return Slice(content, start.depth - depth, end.depth - depth);
  }

  Node replace(int from, int to, Slice slice) =>
      replaceBetween(resolve(from), resolve(to), slice);

  Node? nodeAt(int pos) {
    for (var node = this; ;) {
      final (:index, :offset) = node.content.findIndex(pos);
      final child = node.maybeChild(index);
      if (child == null || offset == pos || child is TextNode) return child;
      pos -= offset + 1;
      node = child;
    }
  }

  ResolvedPos resolve(int pos) => ResolvedPos.resolveCached(this, pos);

  ResolvedPos resolveNoCache(int pos) => ResolvedPos.resolve(this, pos);

  bool rangeHasMark(int from, int to, MarkType type) {
    var found = false;
    if (to > from) {
      nodesBetween(from, to, (node, _, _) {
        if (type.isInSet(node.marks)) found = true;
        return !found;
      });
    }
    return found;
  }

  ContentMatch contentMatchAt(int index) {
    final match = type.contentMatch.matchFragment(content, 0, index);
    if (match == null) {
      throw StateError('Called contentMatchAt on a node with invalid content');
    }
    return match;
  }

  bool canReplace(int from, int to, [Fragment? replacement]) {
    final content = replacement ?? Fragment.empty;
    final end = contentMatchAt(from)
        .matchFragment(content)
        ?.matchFragment(this.content, to);
    return end != null &&
        end.validEnd &&
        content.content.every((node) => type.allowsMarks(node.marks));
  }

  bool canReplaceWith(int from, int to, NodeType type, [List<Mark>? marks]) {
    if (marks != null && !this.type.allowsMarks(marks)) return false;
    final end = contentMatchAt(from)
        .matchType(type)
        ?.matchFragment(content, to);
    return end != null && end.validEnd;
  }

  /// Throws when this node or one below it breaks the schema.
  void check() {
    type.checkContent(content);
    type.attrs.check(attrs, 'node', type.name);
    var copy = Mark.none;
    for (final mark in marks) {
      mark.type.attrs.check(mark.attrs, 'mark', mark.type.name);
      copy = mark.addToSet(copy);
    }
    if (!Mark.sameSet(copy, marks)) {
      final names = marks.map((mark) => mark.type.name).join(',');
      throw ProseMirrorException(
        'Invalid collection of marks for node ${type.name}: $names',
      );
    }
    for (final child in content.content) {
      child.check();
    }
  }

  @override
  String toString() => _wrapMarks(
    content.size > 0 ? '${type.name}(${content.toStringInner()})' : type.name,
  );

  String _wrapMarks(String text) =>
      marks.reversed.fold(text, (inner, mark) => '${mark.type.name}($inner)');

  Json toJson() => JsonObject({
    'type': JsonString(type.name),
    if (attrs.isNotEmpty) 'attrs': JsonObject(attrs),
    if (content.size > 0) 'content': content.toJson(),
    if (marks.isNotEmpty)
      'marks': JsonArray([for (final mark in marks) mark.toJson()]),
  });
}

final class TextNode extends Node {
  final String text;

  TextNode(NodeType type, Attrs attrs, this.text, List<Mark> marks)
    : super(type, attrs, Fragment.empty, marks) {
    if (text.isEmpty) {
      throw const ProseMirrorException('Empty text nodes are not allowed');
    }
  }

  @override
  int get nodeSize => text.length;

  @override
  Node withMarks(List<Mark> marks) =>
      identical(marks, this.marks) ? this : TextNode(type, attrs, text, marks);

  TextNode withText(String text) =>
      text == this.text ? this : TextNode(type, attrs, text, marks);

  @override
  Node cut(int from, int to) => from == 0 && to == text.length
      ? this
      : withText(text.substring(from, to));

  @override
  bool eq(Node other) =>
      sameMarkup(other) && other is TextNode && other.text == text;

  @override
  String toString() => _wrapMarks(jsonEncode(text));

  @override
  Json toJson() => JsonObject({
    'type': JsonString(type.name),
    if (attrs.isNotEmpty) 'attrs': JsonObject(attrs),
    if (marks.isNotEmpty)
      'marks': JsonArray([for (final mark in marks) mark.toJson()]),
    'text': JsonString(text),
  });
}
