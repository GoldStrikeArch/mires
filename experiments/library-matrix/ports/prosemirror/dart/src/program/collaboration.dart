import '../model/model.dart';
import '../transform/transform.dart';
import 'author.dart';
import 'hash.dart';

/// Merges the steps that can be merged with the one before them.
List<Step> compress(Iterable<Step> steps) {
  final result = <Step>[];
  for (final step in steps) {
    final merged = result.lastOrNull?.merge(step);
    if (merged != null) {
      result.last = merged;
    } else {
      result.add(step);
    }
  }
  return result;
}

/// Moves the steps of one author over those of another, as prosemirror-collab
/// does: undo them, apply the other steps, and apply what is left of them after
/// mapping. A step mirrors the map that undid it.
List<Step> _rebase(List<Entry> entries, List<Step> over, Transform tr) {
  entries.reversed.map(inverseOf).forEach(tr.step);
  over.forEach(tr.step);
  final result = <Step>[];
  var mapFrom = entries.length;
  for (final (:step, inverted: _) in entries) {
    final mapped = step.mapThrough(tr.mapping.slice(mapFrom));
    mapFrom--;
    if (mapped != null && tr.maybeStep(mapped) is Applied) {
      tr.mapping.setMirror(mapFrom, tr.steps.length - 1);
      result.add(mapped);
    }
  }
  return result;
}

/// What one round of concurrent editing did.
typedef Round = ({
  int first,
  int sent,
  int second,
  List<Step> rebased,
  int cursor,
  Node doc,
  bool equal,
});

/// Two authors edit the same document, and the second one's steps are rebased
/// over the first one's.
Round collaborate(Schema schema, Editing editing, Node base, int burst) {
  final first = Author(base);
  final second = Author(base);
  for (var i = 0; i < burst; i++) {
    editing.edit(first);
  }
  for (var i = 0; i < burst; i++) {
    editing.edit(second);
  }
  final sent = [
    for (final step in compress(first.log.map(stepOf)))
      Step.fromJson(schema, step.toJson()),
  ];
  final tr = Transform(second.doc);
  final rebased = _rebase(second.log, sent, tr);
  editing.hash = rebased.fold(editing.hash, hashStep);
  final received = Transform(first.doc);
  rebased.forEach(received.step);
  return (
    first: first.log.length,
    sent: sent.length,
    second: second.log.length,
    rebased: rebased,
    cursor: tr.mapping.map(second.cursor),
    doc: tr.doc,
    equal: received.doc.eq(tr.doc),
  );
}
