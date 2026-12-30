package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable

/** `term` is empty for an edge that consumes nothing. */
final class NfaEdge(val term: Option[NodeType], var to: Int)

/** The states of an automaton as lists of edges: the first is the entry and the last the success state. */
type Nfa = IndexedSeq[collection.IndexedSeq[NfaEdge]]

/** The order of the edges is significant: it decides which content is generated to fill a node. */
def compileToNfa(expression: Expression): Nfa =
  val nfa = mutable.ArrayBuffer(mutable.ArrayBuffer.empty[NfaEdge])

  def node(): Int =
    nfa += mutable.ArrayBuffer.empty
    nfa.length - 1

  def edge(from: Int, to: Int = -1, term: Option[NodeType] = None): NfaEdge =
    val edge = NfaEdge(term, to)
    nfa(from) += edge
    edge

  def connect(edges: ArraySeq[NfaEdge], to: Int): Unit = edges.foreach(_.to = to)

  /** Returns the edges that leave the compiled expression; the caller connects them. */
  def compile(expression: Expression, from: Int): ArraySeq[NfaEdge] = expression match
    case Expression.Choice(options) => options.flatMap(compile(_, from))
    case Expression.Sequence(parts) =>
      val start = parts.init.foldLeft(from) { (from, part) =>
        val open = compile(part, from)
        val next = node()
        connect(open, next)
        next
      }
      compile(parts.last, start)
    case Expression.Star(inner) =>
      val loop = node()
      edge(from, loop)
      connect(compile(inner, loop), loop)
      ArraySeq(edge(loop))
    case Expression.Plus(inner) =>
      val loop = node()
      connect(compile(inner, from), loop)
      connect(compile(inner, loop), loop)
      ArraySeq(edge(loop))
    case Expression.Optional(inner) => edge(from) +: compile(inner, from)
    case Expression.Range(min, max, inner) =>
      val required = (0 until min).foldLeft(from) { (from, _) =>
        val next = node()
        connect(compile(inner, from), next)
        next
      }
      val end = max match
        case None =>
          connect(compile(inner, required), required)
          required
        case Some(max) =>
          (min until max).foldLeft(required) { (from, _) =>
            val next = node()
            edge(from, next)
            connect(compile(inner, from), next)
            next
          }
      ArraySeq(edge(end))
    case Expression.Name(nodeType) => ArraySeq(edge(from, term = Some(nodeType)))

  val open = compile(expression, 0)
  connect(open, node())
  nfa.toIndexedSeq

/** The states that `node` reaches through empty edges, in descending order. States with a single empty edge
  * are left out, as they would only lead to duplicated states.
  */
private def reachable(nfa: Nfa, node: Int): ArraySeq[Int] =
  val result = mutable.ArrayBuffer.empty[Int]
  def scan(node: Int): Unit = nfa(node) match
    case collection.IndexedSeq(edge) if edge.term.isEmpty => scan(edge.to)
    case edges =>
      result += node
      for edge <- edges if edge.term.isEmpty && !result.contains(edge.to) do scan(edge.to)
  scan(node)
  result.sortBy(-_).to(ArraySeq)

def compileToDfa(nfa: Nfa): ContentMatch =
  val labeled = mutable.Map.empty[String, ContentMatch]

  def explore(states: ArraySeq[Int]): ContentMatch =
    val out = mutable.ArrayBuffer.empty[(NodeType, mutable.ArrayBuffer[Int])]
    for
      state <- states
      edge <- nfa(state)
      term <- edge.term
    do
      val targets = out.find(_._1 eq term) match
        case Some((_, known)) => known
        case None =>
          val added = mutable.ArrayBuffer.empty[Int]
          out += term -> added
          added
      for node <- reachable(nfa, edge.to) if !targets.contains(node) do targets += node
    val state = ContentMatch(states.contains(nfa.length - 1))
    labeled(states.mkString(",")) = state
    for (term, targets) <- out do
      val next = targets.sortBy(-_).to(ArraySeq)
      state.next += MatchEdge(term, labeled.getOrElse(next.mkString(","), explore(next)))
    state

  explore(reachable(nfa, 0))
