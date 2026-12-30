import 'dart:math';

import 'attributes.dart';
import 'content_match.dart';
import 'errors.dart';
import 'fragment.dart';
import 'mark.dart';
import 'node.dart';

export 'attributes.dart' show AttributeSpec, Attrs, attrsFromJson;

final class NodeSpec {
  final String content;
  final String? marks;
  final String group;
  final bool inline;
  final bool atom;
  final Map<String, AttributeSpec> attrs;
  final bool code;
  final Whitespace? whitespace;
  final bool definingAsContext;
  final bool definingForContent;
  final bool defining;
  final bool isolating;
  final bool linebreakReplacement;

  const NodeSpec({
    this.content = '',
    this.marks,
    this.group = '',
    this.inline = false,
    this.atom = false,
    this.attrs = const {},
    this.code = false,
    this.whitespace,
    this.definingAsContext = false,
    this.definingForContent = false,
    this.defining = false,
    this.isolating = false,
    this.linebreakReplacement = false,
  });
}

final class MarkSpec {
  final Map<String, AttributeSpec> attrs;
  final bool inclusive;
  final String? excludes;
  final String group;

  const MarkSpec({
    this.attrs = const {},
    this.inclusive = true,
    this.excludes,
    this.group = '',
  });
}

enum Whitespace { pre, normal }

final class NodeType {
  final String name;
  final Schema schema;
  final NodeSpec spec;
  final Attributes attrs;
  final Attrs? defaultAttrs;
  final bool isText;
  final bool isBlock;
  final List<String> _groups;

  // The schema fills these in when all types exist.
  late final ContentMatch contentMatch;
  late final bool inlineContent;

  /// The marks that the content can have, or null for all.
  late final List<MarkType>? markSet;

  factory NodeType(String name, Schema schema, NodeSpec spec) =>
      NodeType._(name, schema, spec, Attributes(name, spec.attrs));

  NodeType._(this.name, this.schema, this.spec, this.attrs)
    : defaultAttrs = attrs.defaults,
      isText = name == 'text',
      isBlock = !spec.inline && name != 'text',
      _groups = spec.group.split(' ');

  bool get isInline => !isBlock;
  bool get isTextblock => isBlock && inlineContent;
  bool get isLeaf => identical(contentMatch, ContentMatch.empty);
  bool get isAtom => isLeaf || spec.atom;
  Whitespace get whitespace =>
      spec.whitespace ?? (spec.code ? Whitespace.pre : Whitespace.normal);
  bool get hasRequiredAttrs => attrs.hasRequired;

  /// Whether a node of this type can be made up to fill required content.
  bool get isGeneratable => !(isText || hasRequiredAttrs);

  bool isInGroup(String group) => _groups.contains(group);

  bool compatibleContent(NodeType other) =>
      identical(this, other) || contentMatch.compatible(other.contentMatch);

  Attrs _computeAttrs(Attrs? attrs) => attrs == null && defaultAttrs != null
      ? defaultAttrs!
      : this.attrs.compute(attrs);

  Node create({Attrs? attrs, Fragment? content, List<Mark>? marks}) {
    if (isText) {
      throw const ProseMirrorException(
        "NodeType.create can't construct text nodes",
      );
    }
    return Node(
      this,
      _computeAttrs(attrs),
      content ?? Fragment.empty,
      Mark.setFrom(marks),
    );
  }

  Node createChecked({Attrs? attrs, Fragment? content, List<Mark>? marks}) {
    final checked = content ?? Fragment.empty;
    checkContent(checked);
    return Node(this, _computeAttrs(attrs), checked, Mark.setFrom(marks));
  }

  /// Like [create], but adds the nodes that are missing around `content`. Null
  /// if that is impossible.
  Node? createAndFill({Attrs? attrs, Fragment? content, List<Mark>? marks}) {
    final computed = _computeAttrs(attrs);
    var filled = content ?? Fragment.empty;
    if (filled.size > 0) {
      final before = contentMatch.fillBefore(filled);
      if (before == null) return null;
      filled = before.append(filled);
    }
    final after = contentMatch
        .matchFragment(filled)
        ?.fillBefore(Fragment.empty, toEnd: true);
    if (after == null) return null;
    return Node(this, computed, filled.append(after), Mark.setFrom(marks));
  }

  bool validContent(Fragment content) {
    final result = contentMatch.matchFragment(content);
    return result != null &&
        result.validEnd &&
        content.content.every((node) => allowsMarks(node.marks));
  }

  void checkContent(Fragment content) {
    if (!validContent(content)) {
      final text = content.toString();
      throw ProseMirrorException(
        'Invalid content for node $name: ${text.substring(0, min(50, text.length))}',
      );
    }
  }

  bool allowsMarkType(MarkType type) => markSet?.contains(type) ?? true;

  bool allowsMarks(List<Mark> marks) =>
      markSet == null || marks.every((mark) => allowsMarkType(mark.type));

  List<Mark> allowedMarks(List<Mark> marks) {
    if (markSet == null) return marks;
    final allowed = [
      for (final mark in marks)
        if (allowsMarkType(mark.type)) mark,
    ];
    if (allowed.length == marks.length) return marks;
    return allowed.isEmpty ? Mark.none : allowed;
  }
}

final class MarkType {
  final String name;
  final int rank;
  final MarkSpec spec;
  final Attributes attrs;
  late final List<MarkType> excluded;
  late final Mark? _instance = switch (attrs.defaults) {
    null => null,
    final defaults => Mark(this, defaults),
  };

  MarkType(this.name, this.rank, this.spec)
    : attrs = Attributes(name, spec.attrs);

  Mark create([Attrs? attrs]) =>
      (attrs == null ? _instance : null) ??
      Mark(this, this.attrs.compute(attrs));

  bool isInSet(List<Mark> set) => set.any((mark) => identical(mark.type, this));

  bool excludes(MarkType other) => excluded.contains(other);
}

final class Schema {
  final Map<String, NodeType> nodes = {};
  final Map<String, MarkType> marks = {};
  late final NodeType topNodeType;
  late final NodeType textType;

  /// The inline leaf that stands for a line break in nodes that do not keep
  /// newlines.
  late final NodeType? linebreakReplacement;

  Schema(
    Map<String, NodeSpec> nodeSpecs,
    Map<String, MarkSpec> markSpecs, {
    String topNode = 'doc',
  }) {
    for (final MapEntry(key: name, value: spec) in nodeSpecs.entries) {
      nodes[name] = NodeType(name, this, spec);
    }
    for (final MapEntry(key: name, value: spec) in markSpecs.entries) {
      marks[name] = MarkType(name, marks.length, spec);
    }
    topNodeType = nodeType(topNode);
    textType = nodeType('text');
    final matches = <String, ContentMatch>{};
    for (final type in nodes.values) {
      type.contentMatch = matches.putIfAbsent(
        type.spec.content,
        () => ContentMatch.parse(type.spec.content, nodes),
      );
      type.inlineContent = type.contentMatch.inlineContent;
      type.markSet = switch (type.spec.marks) {
        '_' => null,
        null when type.inlineContent => null,
        null || '' => const [],
        final names => _gatherMarks(names),
      };
    }
    linebreakReplacement = nodes.values
        .where((type) => type.spec.linebreakReplacement)
        .firstOrNull;
    for (final type in marks.values) {
      type.excluded = switch (type.spec.excludes) {
        null => [type],
        '' => const [],
        final names => _gatherMarks(names),
      };
    }
  }

  List<MarkType> _gatherMarks(String names) => [
    for (final name in names.split(' ')) ..._marksNamed(name),
  ];

  List<MarkType> _marksNamed(String name) {
    final mark = marks[name];
    if (mark != null) return [mark];
    final found = [
      for (final mark in marks.values)
        if (name == '_' || mark.spec.group.split(' ').contains(name)) mark,
    ];
    if (found.isEmpty) throw ProseMirrorException("Unknown mark type: '$name'");
    return found;
  }

  Node node(String name, {Attrs? attrs, Fragment? content}) =>
      nodeType(name).createChecked(attrs: attrs, content: content);

  Node text(String text, [List<Mark>? marks]) =>
      TextNode(textType, textType.defaultAttrs!, text, Mark.setFrom(marks));

  NodeType nodeType(String? name) =>
      nodes[name] ?? (throw ProseMirrorException('Unknown node type: $name'));
}
