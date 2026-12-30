import 'automaton.dart';
import 'content_expression.dart';
import 'fragment.dart';
import 'schema.dart';

final class MatchEdge {
  final NodeType type;
  final ContentMatch next;

  MatchEdge(this.type, this.next);
}

/// A state of the automaton that a content expression compiles to.
final class ContentMatch {
  final bool validEnd;
  final List<MatchEdge> next = [];
  final List<(NodeType, List<NodeType>?)> _wrapCache = [];

  ContentMatch({required this.validEnd});

  static final empty = ContentMatch(validEnd: true);

  factory ContentMatch.parse(String source, Map<String, NodeType> nodeTypes) {
    final stream = TokenStream(source, nodeTypes);
    if (stream.next == null) return empty;
    final expression = parseExpression(stream);
    if (stream.next != null) stream.fail('Unexpected trailing text');
    final match = compileToDfa(compileToNfa(expression));
    _checkForDeadEnds(match, stream);
    return match;
  }

  ContentMatch? matchType(NodeType type) {
    for (final edge in next) {
      if (identical(edge.type, type)) return edge.next;
    }
    return null;
  }

  ContentMatch? matchFragment(Fragment fragment, [int start = 0, int? end]) {
    ContentMatch? current = this;
    final stop = end ?? fragment.childCount;
    for (var i = start; current != null && i < stop; i++) {
      current = current.matchType(fragment.child(i).type);
    }
    return current;
  }

  bool get inlineContent => next.isNotEmpty && next.first.type.isInline;

  bool compatible(ContentMatch other) =>
      next.any((edge) => other.matchType(edge.type) != null);

  /// The nodes to insert before `after` so that it matches here, and up to a
  /// valid end with `toEnd`.
  Fragment? fillBefore(
    Fragment after, {
    bool toEnd = false,
    int startIndex = 0,
  }) {
    final seen = [this];
    Fragment? search(ContentMatch match, List<NodeType> types) {
      final finished = match.matchFragment(after, startIndex);
      if (finished != null && (!toEnd || finished.validEnd)) {
        return Fragment.from([for (final type in types) type.createAndFill()!]);
      }
      for (final MatchEdge(:type, :next) in match.next) {
        if (type.isGeneratable && !seen.contains(next)) {
          seen.add(next);
          final found = search(next, [...types, type]);
          if (found != null) return found;
        }
      }
      return null;
    }

    return search(this, const []);
  }

  /// The shortest list of node types that `target` can be wrapped in to fit
  /// here.
  List<NodeType>? findWrapping(NodeType target) {
    for (final (type, wrapping) in _wrapCache) {
      if (identical(type, target)) return wrapping;
    }
    final computed = _computeWrapping(target);
    _wrapCache.add((target, computed));
    return computed;
  }

  List<NodeType>? _computeWrapping(NodeType target) {
    final seen = <String>{};
    final active = [_Active(this, null, null)];
    while (active.isNotEmpty) {
      final current = active.removeAt(0);
      if (current.match.matchType(target) != null) return current.types;
      for (final MatchEdge(:type, :next) in current.match.next) {
        if (!type.isLeaf &&
            !type.hasRequiredAttrs &&
            !seen.contains(type.name) &&
            (current.type == null || next.validEnd)) {
          active.add(_Active(type.contentMatch, type, current));
          seen.add(type.name);
        }
      }
    }
    return null;
  }

  @override
  String toString() {
    final seen = <ContentMatch>[];
    void scan(ContentMatch match) {
      seen.add(match);
      for (final edge in match.next) {
        if (!seen.contains(edge.next)) scan(edge.next);
      }
    }

    scan(this);
    return [
      for (final (i, match) in seen.indexed)
        '$i${match.validEnd ? '*' : ' '} ${[for (final edge in match.next) '${edge.type.name}->${seen.indexOf(edge.next)}'].join(', ')}',
    ].join('\n');
  }
}

/// A content match that the search for a wrapping has reached, and how.
final class _Active {
  final ContentMatch match;
  final NodeType? type;
  final _Active? via;

  _Active(this.match, this.type, this.via);

  List<NodeType> get types => [...?via?.types, ?type];
}

void _checkForDeadEnds(ContentMatch match, TokenStream stream) {
  final work = [match];
  for (var i = 0; i < work.length; i++) {
    final state = work[i];
    var dead = !state.validEnd;
    for (final MatchEdge(:type, :next) in state.next) {
      if (dead && type.isGeneratable) dead = false;
      if (!work.contains(next)) work.add(next);
    }
    if (dead) {
      final names = state.next.map((edge) => edge.type.name).join(', ');
      stream.fail(
        'Only non-generatable nodes ($names) in a required position '
        '(see https://prosemirror.net/docs/guide/#generatable)',
      );
    }
  }
}
