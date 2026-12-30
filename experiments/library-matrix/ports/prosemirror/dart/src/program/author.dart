import 'dart:math';

import '../model/model.dart';
import '../transform/transform.dart';
import 'commands.dart';
import 'hash.dart';
import 'random.dart';

/// A step with the step that undoes it.
typedef Entry = ({Step step, Step inverted});

Step stepOf(Entry entry) => entry.step;
Step inverseOf(Entry entry) => entry.inverted;

/// An author's copy of the document, with a log of all its steps and a history
/// that can be undone.
final class Author {
  Node doc;
  int cursor = 0;
  List<int> anchors = const [0, 0, 0, 0];
  final List<Entry> log = [];
  final List<Entry> done = [];
  final List<Entry> undone = [];

  Author(this.doc);
}

/// Applies up to `count` entries from the top of a history stack, and returns
/// them.
List<Entry> replay(
  Transform tr,
  List<Entry> stack,
  int count,
  Step Function(Entry) direction,
) {
  final entries = stack.reversed.take(count).toList();
  for (final entry in entries) {
    tr.step(direction(entry));
  }
  return entries;
}

/// How often an operation was applied, had nothing to do, and was rejected.
final class Tally {
  int applied = 0;
  int idle = 0;
  int rejected = 0;
}

typedef _Operation = ({
  /// In percent.
  int weight,

  /// Runs the operation, and returns whether it did anything.
  bool Function(Author author, Transform tr, Choice choice) run,
});

/// Makes random edits, and keeps the running hash and the counts.
final class Editing {
  final Mulberry32 _random;
  final List<_Operation> _operations = [];
  final List<Tally> tallies = [];
  final List<String> rejections = [];
  int hash = 0;

  Editing(this._random, Commands commands) {
    _operations.addAll([
      _command(26, commands.type),
      _command(12, commands.backspace),
      _command(6, commands.deleteRange),
      _command(10, commands.toggleMark),
      _command(8, commands.split),
      _command(6, commands.join),
      _command(5, commands.wrap),
      _command(5, commands.lift),
      _command(5, commands.setBlockType),
      _command(5, commands.paste),
      _command(3, commands.insertNode),
      _command(3, commands.setAttrs),
      _command(1, commands.nodeMark),
      _command(1, commands.move),
      _command(2, commands.raw),
      (weight: 1, run: _undo),
      (weight: 1, run: _redo),
    ]);
    tallies.addAll(_operations.map((_) => Tally()));
  }

  void edit(Author author) {
    var roll = _random.below(100);
    var index = 0;
    while (roll >= _operations[index].weight) {
      roll -= _operations[index++].weight;
    }
    final jump = _random.next();
    final at = _random.next();
    final span = _random.next();
    final far = _random.next();
    final pick = _random.below(0x10000);
    final doc = author.doc;
    final near = author.cursor + (at * 41).floor() - 20;
    final from = jump < 0.2
        ? anywhere(doc, at)
        : settle(doc, max(0, min(doc.content.size, near)));
    final to = after(doc, from, span * span * 24);
    final choice = (from: from, to: to, span: span, far: far, pick: pick);
    final tally = tallies[index];
    try {
      if (_operations[index].run(author, Transform(doc), choice)) {
        tally.applied++;
      } else {
        tally.idle++;
      }
    } on ProseMirrorException catch (error) {
      tally.rejected++;
      hash = hashString(hash, error.message);
      rejections.add(error.message);
    }
  }

  _Operation _command(int weight, void Function(Transform, Choice) command) => (
    weight: weight,
    run: (author, tr, choice) {
      command(tr, choice);
      if (tr.docChanged) {
        author.done.addAll(_commit(author, tr, choice.from));
        author.undone.clear();
      }
      return tr.docChanged;
    },
  );

  bool _undo(Author author, Transform tr, Choice choice) =>
      _travel(author, tr, choice, author.done, author.undone, inverseOf);

  bool _redo(Author author, Transform tr, Choice choice) =>
      _travel(author, tr, choice, author.undone, author.done, stepOf);

  /// Moves a run of entries from one history stack to the other.
  bool _travel(
    Author author,
    Transform tr,
    Choice choice,
    List<Entry> source,
    List<Entry> target,
    Step Function(Entry) direction,
  ) {
    final entries = replay(tr, source, 1 + choice.pick % 16, direction);
    _commit(author, tr, choice.from);
    source.length -= entries.length;
    target.addAll(entries);
    return entries.isNotEmpty;
  }

  // The library checks the nodes along the edges of a replacement only. When it
  // closes an open node of a slice, the result can have invalid content, and
  // undoing that step would fail later.
  void _validate(Node doc, int from, int to) =>
      doc.nodesBetween(from, to, (node, _, _) {
        node.type.checkContent(node.content);
        return true;
      });

  List<Entry> _commit(Author author, Transform tr, int from) {
    final range = tr.changedRange();
    if (range != null) _validate(tr.doc, range.from, range.to);
    final entries = [
      for (final (i, step) in tr.steps.indexed)
        (step: step, inverted: step.invert(tr.docs[i])),
    ];
    for (final (:step, :inverted) in entries) {
      hash = hashStep(hashStep(hash, step), inverted);
    }
    author.log.addAll(entries);
    tr.mapping.maps
        .fold(StepMap.empty, (composed, map) => composed.compose(map))
        .forEach((oldStart, oldEnd, newStart, newEnd) {
          hash = [oldStart, oldEnd, newStart, newEnd].fold(hash, mix);
        });
    author.anchors = [
      for (final (i, pos) in author.anchors.indexed)
        _mapAnchor(tr.mapping.mapResult(pos, i.isOdd ? 1 : -1), from),
    ];
    author.cursor = range?.to ?? from;
    final cursorBefore = tr.mapping.invert().map(author.cursor, -1);
    hash = mix(mix(hash, cursorBefore), tr.doc.content.size);
    author.doc = tr.doc;
    return entries;
  }

  int _mapAnchor(MapResult result, int from) {
    final flags =
        (result.deleted ? 1 : 0) +
        (result.deletedBefore ? 2 : 0) +
        (result.deletedAfter ? 4 : 0) +
        (result.deletedAcross ? 8 : 0);
    hash = mix(mix(hash, result.pos), flags);
    return result.deleted ? from : result.pos;
  }
}
