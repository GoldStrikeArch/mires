import 'content_expression.dart';
import 'content_match.dart';
import 'schema.dart';

/// An edge of the automaton. `term` is null when it consumes nothing.
final class NfaEdge {
  final NodeType? term;
  int? to;

  NfaEdge(this.term, this.to);
}

/// The states of the automaton, as lists of edges. The first is the entry and
/// the last the success state. The order of the edges is significant: it
/// decides which content is generated to fill a node.
typedef Nfa = List<List<NfaEdge>>;

Nfa compileToNfa(Expression expression) {
  final nfa = <List<NfaEdge>>[[]];

  int addNode() {
    nfa.add([]);
    return nfa.length - 1;
  }

  NfaEdge addEdge(int from, {int? to, NodeType? term}) {
    final edge = NfaEdge(term, to);
    nfa[from].add(edge);
    return edge;
  }

  void connect(List<NfaEdge> edges, int to) {
    for (final edge in edges) {
      edge.to = to;
    }
  }

  /// Returns the edges that leave the compiled expression, for the caller to
  /// connect.
  List<NfaEdge> compile(Expression expression, int from) {
    switch (expression) {
      case Choice(:final options):
        return [for (final option in options) ...compile(option, from)];
      case Sequence(:final parts):
        var start = from;
        for (final part in parts.take(parts.length - 1)) {
          final edges = compile(part, start);
          connect(edges, start = addNode());
        }
        return compile(parts.last, start);
      case Star(:final inner):
        final loop = addNode();
        addEdge(from, to: loop);
        connect(compile(inner, loop), loop);
        return [addEdge(loop)];
      case Plus(:final inner):
        final loop = addNode();
        connect(compile(inner, from), loop);
        connect(compile(inner, loop), loop);
        return [addEdge(loop)];
      case Optional(:final inner):
        return [addEdge(from), ...compile(inner, from)];
      case Range(:final min, :final max, :final inner):
        var current = from;
        for (var i = 0; i < min; i++) {
          final next = addNode();
          connect(compile(inner, current), next);
          current = next;
        }
        if (max == null) {
          connect(compile(inner, current), current);
        } else {
          for (var i = min; i < max; i++) {
            final next = addNode();
            addEdge(current, to: next);
            connect(compile(inner, current), next);
            current = next;
          }
        }
        return [addEdge(current)];
      case Name(:final type):
        return [addEdge(from, term: type)];
    }
  }

  connect(compile(expression, 0), addNode());
  return nfa;
}

int _descending(int a, int b) => b - a;

/// The states that `node` reaches through empty edges, in descending order.
/// States with a single empty edge are left out, as they would only lead to
/// duplicated states.
List<int> _reachable(Nfa nfa, int node) {
  final result = <int>[];
  void scan(int node) {
    final edges = nfa[node];
    if (edges.length == 1 && edges.first.term == null) {
      return scan(edges.first.to!);
    }
    result.add(node);
    for (final NfaEdge(:term, :to!) in edges) {
      if (term == null && !result.contains(to)) scan(to);
    }
  }

  scan(node);
  return result..sort(_descending);
}

ContentMatch compileToDfa(Nfa nfa) {
  final labeled = <String, ContentMatch>{};

  ContentMatch explore(List<int> states) {
    final out = <(NodeType, List<int>)>[];
    for (final state in states) {
      for (final NfaEdge(:term, :to!) in nfa[state]) {
        if (term == null) continue;
        List<int>? targets;
        for (final (type, set) in out) {
          if (identical(type, term)) targets = set;
        }
        for (final node in _reachable(nfa, to)) {
          if (targets == null) out.add((term, targets = []));
          if (!targets.contains(node)) targets.add(node);
        }
      }
    }
    final match = ContentMatch(validEnd: states.contains(nfa.length - 1));
    labeled[states.join(',')] = match;
    for (final (type, targets) in out) {
      targets.sort(_descending);
      final next = labeled[targets.join(',')] ?? explore(targets);
      match.next.add(MatchEdge(type, next));
    }
    return match;
  }

  return explore(_reachable(nfa, 0));
}
