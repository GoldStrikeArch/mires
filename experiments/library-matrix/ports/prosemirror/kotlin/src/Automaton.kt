package prosemirror

/** `term` is null for an edge that consumes nothing. */
class NfaEdge(val term: NodeType?, var to: Int)

/**
 * The states of the automaton, as lists of edges. The first is the entry and the last the success state.
 * The order of the edges is significant: it decides which content is generated to fill a node.
 */
fun compileToNfa(expression: Expression): List<List<NfaEdge>> {
    val nfa = mutableListOf(mutableListOf<NfaEdge>())

    fun node(): Int {
        nfa.add(mutableListOf())
        return nfa.lastIndex
    }

    fun edge(from: Int, to: Int = -1, term: NodeType? = null) = NfaEdge(term, to).also { nfa[from].add(it) }

    fun connect(edges: List<NfaEdge>, to: Int) {
        for (edge in edges) edge.to = to
    }

    /** Returns the edges that leave the compiled expression; the caller connects them. */
    fun compile(expression: Expression, from: Int): List<NfaEdge> = when (expression) {
        is Expression.Choice -> expression.options.flatMap { compile(it, from) }
        is Expression.Sequence -> {
            var start = from
            for (part in expression.parts.dropLast(1)) {
                val next = compile(part, start)
                start = node()
                connect(next, start)
            }
            compile(expression.parts.last(), start)
        }
        is Expression.Star -> {
            val loop = node()
            edge(from, loop)
            connect(compile(expression.inner, loop), loop)
            listOf(edge(loop))
        }
        is Expression.Plus -> {
            val loop = node()
            connect(compile(expression.inner, from), loop)
            connect(compile(expression.inner, loop), loop)
            listOf(edge(loop))
        }
        is Expression.Optional -> listOf(edge(from)) + compile(expression.inner, from)
        is Expression.Range -> {
            var current = from
            repeat(expression.min) {
                val next = node()
                connect(compile(expression.inner, current), next)
                current = next
            }
            if (expression.max == null) {
                connect(compile(expression.inner, current), current)
            } else {
                for (i in expression.min until expression.max) {
                    val next = node()
                    edge(current, next)
                    connect(compile(expression.inner, current), next)
                    current = next
                }
            }
            listOf(edge(current))
        }
        is Expression.Name -> listOf(edge(from, term = expression.type))
    }

    connect(compile(expression, 0), node())
    return nfa
}

/**
 * The states that `node` reaches through empty edges, in descending order. States with a single empty
 * edge are left out, as they would only lead to duplicated states.
 */
private fun reachable(nfa: List<List<NfaEdge>>, node: Int): List<Int> {
    val result = mutableListOf<Int>()
    fun scan(node: Int) {
        val edges = nfa[node]
        if (edges.size == 1 && edges[0].term == null) return scan(edges[0].to)
        result.add(node)
        for (edge in edges) if (edge.term == null && edge.to !in result) scan(edge.to)
    }
    scan(node)
    return result.sortedDescending()
}

fun compileToDfa(nfa: List<List<NfaEdge>>): ContentMatch {
    val labeled = mutableMapOf<String, ContentMatch>()

    fun explore(states: List<Int>): ContentMatch {
        val out = mutableListOf<Pair<NodeType, MutableList<Int>>>()
        for (state in states) {
            for (edge in nfa[state]) {
                val term = edge.term ?: continue
                var set = out.lastOrNull { it.first === term }?.second
                for (node in reachable(nfa, edge.to)) {
                    val target = set ?: mutableListOf<Int>().also {
                        set = it
                        out.add(term to it)
                    }
                    if (node !in target) target.add(node)
                }
            }
        }
        val match = ContentMatch(nfa.lastIndex in states)
        labeled[states.joinToString(",")] = match
        for ((term, targets) in out) {
            val next = targets.sortedDescending()
            match.next.add(MatchEdge(term, labeled[next.joinToString(",")] ?: explore(next)))
        }
        return match
    }

    return explore(reachable(nfa, 0))
}
