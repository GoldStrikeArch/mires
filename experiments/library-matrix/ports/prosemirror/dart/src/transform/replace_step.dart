part of 'step.dart';

final class ReplaceStep extends Step {
  final int from;
  final int to;
  final Slice slice;

  /// Fail when the step would overwrite content, rather than only open and
  /// close tokens.
  final bool structure;

  ReplaceStep(this.from, this.to, this.slice, {this.structure = false});

  factory ReplaceStep.fromJson(Schema schema, JsonObject json) => ReplaceStep(
    _position(json, 'from', 'ReplaceStep'),
    _position(json, 'to', 'ReplaceStep'),
    Slice.fromJson(schema, json['slice']),
    structure: json['structure'] == const JsonBool(true),
  );

  @override
  String get id => 'replace';

  @override
  StepResult apply(Node doc) {
    if (structure && _contentBetween(doc, from, to)) {
      return Failed('Structure replace would overwrite content');
    }
    return StepResult.fromReplace(doc, from, to, slice);
  }

  @override
  StepMap get map => StepMap([from, to - from, slice.size]);

  @override
  Step invert(Node doc) =>
      ReplaceStep(from, from + slice.size, doc.slice(from, to));

  @override
  Step? mapThrough(Mappable mapping) {
    final end = mapping.mapResult(to, -1);
    final start = mapping.mapResult(from);
    if (start.deletedAcross && end.deletedAcross) return null;
    return ReplaceStep(
      start.pos,
      max(start.pos, end.pos),
      slice,
      structure: structure,
    );
  }

  @override
  Step? merge(Step other) {
    if (other is! ReplaceStep || other.structure || structure) return null;
    if (from + slice.size == other.from &&
        slice.openEnd == 0 &&
        other.slice.openStart == 0) {
      final end = to + (other.to - other.from);
      return ReplaceStep(from, end, _join(slice, other.slice));
    }
    if (other.to == from && slice.openStart == 0 && other.slice.openEnd == 0) {
      return ReplaceStep(other.from, to, _join(other.slice, slice));
    }
    return null;
  }

  static Slice _join(Slice before, Slice after) => before.size + after.size == 0
      ? Slice.empty
      : Slice(
          before.content.append(after.content),
          before.openStart,
          after.openEnd,
        );

  @override
  Map<String, Json> get _fields => {
    'from': JsonNumber(from),
    'to': JsonNumber(to),
    if (slice.size > 0) 'slice': slice.toJson(),
    if (structure) 'structure': const JsonBool(true),
  };
}

/// Replaces a range but keeps the part between `gapFrom` and `gapTo`, which
/// moves to `insert` in the slice.
final class ReplaceAroundStep extends Step {
  final int from;
  final int to;
  final int gapFrom;
  final int gapTo;
  final Slice slice;
  final int insert;
  final bool structure;

  ReplaceAroundStep(
    this.from,
    this.to,
    this.gapFrom,
    this.gapTo,
    this.slice,
    this.insert, {
    this.structure = false,
  });

  factory ReplaceAroundStep.fromJson(Schema schema, JsonObject json) {
    int position(String field) => _position(json, field, 'ReplaceAroundStep');
    return ReplaceAroundStep(
      position('from'),
      position('to'),
      position('gapFrom'),
      position('gapTo'),
      Slice.fromJson(schema, json['slice']),
      position('insert'),
      structure: json['structure'] == const JsonBool(true),
    );
  }

  @override
  String get id => 'replaceAround';

  @override
  StepResult apply(Node doc) {
    if (structure &&
        (_contentBetween(doc, from, gapFrom) ||
            _contentBetween(doc, gapTo, to))) {
      return Failed('Structure gap-replace would overwrite content');
    }
    final gap = doc.slice(gapFrom, gapTo);
    if (gap.openStart > 0 || gap.openEnd > 0) {
      return Failed('Gap is not a flat range');
    }
    final inserted = slice.insertAt(insert, gap.content);
    if (inserted == null) return Failed('Content does not fit in gap');
    return StepResult.fromReplace(doc, from, to, inserted);
  }

  @override
  StepMap get map => StepMap([
    ...[from, gapFrom - from, insert],
    ...[gapTo, to - gapTo, slice.size - insert],
  ]);

  @override
  Step invert(Node doc) {
    final gap = gapTo - gapFrom;
    return ReplaceAroundStep(
      from,
      from + slice.size + gap,
      from + insert,
      from + insert + gap,
      doc.slice(from, to).removeBetween(gapFrom - from, gapTo - from),
      gapFrom - from,
      structure: structure,
    );
  }

  @override
  Step? mapThrough(Mappable mapping) {
    final start = mapping.mapResult(from);
    final end = mapping.mapResult(to, -1);
    final gapStart = from == gapFrom ? start.pos : mapping.map(gapFrom, -1);
    final gapEnd = to == gapTo ? end.pos : mapping.map(gapTo);
    if (start.deletedAcross && end.deletedAcross ||
        gapStart < start.pos ||
        gapEnd > end.pos ||
        gapStart > gapEnd) {
      return null;
    }
    return ReplaceAroundStep(
      start.pos,
      end.pos,
      gapStart,
      gapEnd,
      slice,
      insert,
      structure: structure,
    );
  }

  @override
  Map<String, Json> get _fields => {
    'from': JsonNumber(from),
    'to': JsonNumber(to),
    'gapFrom': JsonNumber(gapFrom),
    'gapTo': JsonNumber(gapTo),
    'insert': JsonNumber(insert),
    if (slice.size > 0) 'slice': slice.toJson(),
    if (structure) 'structure': const JsonBool(true),
  };
}

/// Whether there is more than closing and opening tokens between two positions.
bool _contentBetween(Node doc, int from, int to) {
  final start = doc.resolve(from);
  var distance = to - from;
  var depth = start.depth;
  while (distance > 0 &&
      depth > 0 &&
      start.indexAfter(depth) == start.node(depth).childCount) {
    depth--;
    distance--;
  }
  var next = start.node(depth).maybeChild(start.indexAfter(depth));
  for (; distance > 0; distance--) {
    if (next == null || next.isLeaf) return true;
    next = next.firstChild;
  }
  return false;
}
