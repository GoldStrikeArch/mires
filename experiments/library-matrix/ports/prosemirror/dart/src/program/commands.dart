import 'dart:math';

import '../model/model.dart';
import '../transform/transform.dart';
import 'content.dart';

/// The random choices of one edit.
typedef Choice = ({int from, int to, double span, double far, int pick});

/// Never splits a surrogate pair, like the selections an editor gets from the
/// browser.
int settle(Node doc, int pos) {
  final at = doc.resolve(pos);
  final offset = at.textOffset;
  if (offset == 0) return pos;
  final TextNode(:text) = at.parent.child(at.index()) as TextNode;
  return text.codeUnitAt(offset) & 0xfc00 == 0xdc00 ? pos - 1 : pos;
}

int after(Node doc, int from, double distance) =>
    settle(doc, min(doc.content.size, from + distance.floor()));

int anywhere(Node doc, double at) =>
    settle(doc, (at * (doc.content.size + 1)).floor());

/// What the user does. Each command edits the transform, or leaves it alone
/// when it does not apply.
final class Commands {
  final Content _content;

  Commands(this._content);

  Schema get _schema => _content.schema;

  // A text selection starts and ends in textblocks.
  Slice _copy(Node doc, int from, int to, {bool includeParents = false}) =>
      doc.resolve(from).parent.inlineContent &&
          doc.resolve(to).parent.inlineContent
      ? doc.slice(from, to, includeParents: includeParents)
      : Slice.empty;

  void type(Transform tr, Choice choice) {
    final from = tr.doc.resolve(choice.from);
    final text = _content.write(
      1 + choice.pick % 20,
      lines: from.parent.type.spec.code,
    );
    if (from.parent.inlineContent) {
      final end = choice.pick % 4 != 0 ? choice.from : choice.to;
      tr.replaceWith(choice.from, end, _schema.text(text, from.marks));
    } else {
      final content = Fragment.of(_schema.text(text));
      tr.insert(
        choice.from,
        _content.paragraph.createChecked(content: content),
      );
    }
  }

  void backspace(Transform tr, Choice choice) =>
      tr.delete(choice.from, choice.to);

  void deleteRange(Transform tr, Choice choice) => tr.deleteRange(
    choice.from,
    after(tr.doc, choice.to, choice.far * choice.far * 120),
  );

  void toggleMark(Transform tr, Choice choice) {
    final (:from, :to, :pick, span: _, far: _) = choice;
    final mark = switch (pick % 6) {
      0 => _content.link(pick),
      1 => _content.comment(pick),
      2 => _content.em,
      3 => _content.strong,
      4 => _content.code,
      _ => null,
    };
    if (mark == null) {
      tr.removeAllMarks(from, to);
    } else if (!tr.doc.rangeHasMark(from, to, mark.type)) {
      tr.addMark(from, to, mark);
    } else if (pick & 64 != 0) {
      tr.removeMarksOfType(from, to, mark.type);
    } else {
      tr.removeMark(from, to, mark);
    }
  }

  void split(Transform tr, Choice choice) {
    final from = tr.doc.resolve(choice.from);
    final depth = 1 + choice.pick % 2;
    final afterHeading =
        from.parentOffset == from.parent.content.size &&
        identical(from.parent.type, _content.heading);
    final typesAfter = [
      if (afterHeading) ...[
        if (depth == 2) null,
        (type: _content.paragraph, attrs: null),
      ],
    ];
    if (canSplit(tr.doc, choice.from, depth, typesAfter)) {
      tr.split(choice.from, depth, typesAfter);
    }
  }

  void join(Transform tr, Choice choice) {
    if (choice.pick % 3 != 0) {
      final dir = choice.pick & 8 != 0 ? 1 : -1;
      final point = joinPoint(tr.doc, choice.from, dir);
      if (point != null) tr.join(point);
      return;
    }
    final from = tr.doc.resolve(choice.from);
    if (from.depth > 0 && canJoin(tr.doc, from.before())) {
      tr.join(from.before());
    }
  }

  void wrap(Transform tr, Choice choice) {
    final range = tr.doc
        .resolve(choice.from)
        .blockRange(tr.doc.resolve(choice.to));
    if (range == null) return;
    final wrapping = switch (choice.pick % 3) {
      0 => findWrapping(range, _content.blockquote),
      1 => findWrapping(range, _content.bulletList),
      _ => findWrapping(
        range,
        _content.orderedList,
        order(1 + choice.pick % 9),
      ),
    };
    if (wrapping != null) tr.wrap(range, wrapping);
  }

  void lift(Transform tr, Choice choice) {
    bool isList(Node node) =>
        identical(node.firstChild?.type, _content.listItem);
    final range = tr.doc
        .resolve(choice.from)
        .blockRange(
          tr.doc.resolve(choice.to),
          choice.pick % 4 != 0 ? null : isList,
        );
    final target = range == null ? null : liftTarget(range);
    if (range != null && target != null) tr.lift(range, target);
  }

  void setBlockType(Transform tr, Choice choice) {
    final (type, attrs) = switch (choice.pick % 3) {
      0 => (_content.paragraph, null),
      1 => (_content.heading, level(1 + choice.pick % 4)),
      _ => (_content.codeBlock, null),
    };
    tr.setBlockType(choice.from, choice.to, type, attrs);
  }

  void paste(Transform tr, Choice choice) {
    final start = anywhere(tr.doc, choice.far);
    final slice = _copy(
      tr.doc,
      start,
      after(tr.doc, start, choice.span * 160),
      includeParents: choice.pick % 8 == 0,
    );
    if (slice.size == 0) return;
    if (choice.pick & 16 != 0) {
      tr.replace(choice.from, choice.to, slice);
    } else {
      tr.replaceRange(choice.from, choice.to, slice);
    }
  }

  void insertNode(Transform tr, Choice choice) {
    final node = switch (choice.pick % 4) {
      0 => _content.horizontalRule.create(),
      1 => _content.randomImage(),
      2 => _content.table.createAndFill()!,
      _ => _content.heading.createChecked(
        attrs: level(2),
        content: Fragment.of(_schema.text(_content.write(5))),
      ),
    };
    final to = choice.pick & 16 != 0 ? choice.to : choice.from;
    tr.replaceRangeWith(choice.from, to, node);
  }

  void setAttrs(Transform tr, Choice choice) {
    final from = tr.doc.resolve(choice.from);
    final value = 1 + choice.pick % 9;
    for (var d = from.depth; d > 0; d--) {
      final type = from.node(d).type;
      final isHeading = identical(type, _content.heading);
      if (!isHeading && !identical(type, _content.orderedList)) continue;
      final pos = from.before(d);
      if (choice.pick & 16 != 0) {
        final attr = isHeading ? 'level' : 'order';
        tr.setNodeAttribute(pos, attr, JsonNumber(value));
      } else {
        final type = isHeading ? _content.paragraph : _content.bulletList;
        tr.setNodeMarkup(pos, type);
      }
      return;
    }
    if (from.depth > 0 && choice.pick & 32 != 0) {
      tr.setNodeMarkup(from.before(), _content.heading, level(value));
    } else {
      tr.setDocAttribute(
        'version',
        choice.pick & 64 != 0 ? JsonNumber(value) : JsonString('x$value'),
      );
    }
  }

  void nodeMark(Transform tr, Choice choice) {
    final end = min(tr.doc.content.size, choice.from + 400);
    (Node, int)? found;
    tr.doc.nodesBetween(choice.from, end, (node, pos, _) {
      if (found == null &&
          pos >= choice.from &&
          identical(node.type, _content.image)) {
        found = (node, pos);
      }
      return found == null;
    });
    if (found case (final node, final pos)) {
      final mark = choice.pick % 3 != 0
          ? _content.comment(choice.pick)
          : _content.em;
      if (!mark.isInSet(node.marks)) {
        tr.addNodeMark(pos, mark);
      } else if (choice.pick & 64 != 0) {
        tr.removeNodeMarks(pos, mark.type);
      } else {
        tr.removeNodeMark(pos, mark);
      }
    }
  }

  void move(Transform tr, Choice choice) {
    final slice = _copy(tr.doc, choice.from, choice.to);
    final target = anywhere(tr.doc, choice.far);
    if (slice.size == 0) return;
    final point = dropPoint(tr.doc, target, slice) ?? target;
    tr.deleteRange(choice.from, choice.to);
    final pos = tr.mapping.map(point);
    if (slice.openStart == 0 &&
        slice.openEnd == 0 &&
        slice.content.childCount == 1) {
      tr.replaceRangeWith(pos, pos, slice.content.child(0));
    } else {
      tr.replaceRange(pos, pos, slice);
    }
  }

  /// Steps that no command has checked, as a faulty or malicious peer would
  /// send them.
  void raw(Transform tr, Choice choice) {
    final (:from, :to, :far, :pick, span: _) = choice;
    final structure = pick & 16 != 0;
    switch (pick % 4) {
      case 0:
        final start = anywhere(tr.doc, far);
        final slice = tr.doc.slice(start, after(tr.doc, start, 30));
        tr.step(ReplaceStep(from, to, slice, structure: structure));
      case 1:
        final end = after(tr.doc, to, far * 40);
        final slice = Slice.closed(Fragment.of(_content.blockquote.create()));
        tr.step(
          ReplaceAroundStep(
            from,
            end,
            from,
            to,
            slice,
            1,
            structure: structure,
          ),
        );
      case 2:
        tr.split(from, min(tr.doc.resolve(from).depth, 1 + (pick >> 4) % 3));
      default:
        final node = tr.doc.nodeAt(from);
        if (node == null ||
            node is TextNode ||
            identical(node.type, _content.heading)) {
          tr.setNodeAttribute(from, 'level', const JsonString('x'));
        }
    }
  }
}
