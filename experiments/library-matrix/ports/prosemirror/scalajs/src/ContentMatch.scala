package prosemirror

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable

final case class MatchEdge(nodeType: NodeType, next: ContentMatch)

/** A step of the search for a wrapping: a state, and the type and the step that led to it. */
private final class Active(val state: ContentMatch, val via: Option[(NodeType, Active)]):
  def types: ArraySeq[NodeType] =
    val result = mutable.ArrayBuffer.empty[NodeType]
    var step = via
    while step.isDefined do
      val (nodeType, previous) = step.get
      result += nodeType
      step = previous.via
    result.reverse.to(ArraySeq)

/** A state of the automaton that a content expression compiles to. */
final class ContentMatch(val validEnd: Boolean):
  /** Filled in while the automaton is built, as states can refer to themselves. */
  val next = mutable.ArrayBuffer.empty[MatchEdge]
  private val wrapCache = mutable.ArrayBuffer.empty[(NodeType, Option[ArraySeq[NodeType]])]

  def matchType(nodeType: NodeType): Option[ContentMatch] =
    next.collectFirst { case MatchEdge(other, next) if other eq nodeType => next }

  def matchFragment(fragment: Fragment, start: Int = 0): Option[ContentMatch] =
    matchFragment(fragment, start, fragment.childCount)

  @tailrec def matchFragment(fragment: Fragment, start: Int, end: Int): Option[ContentMatch] =
    if start >= end then Some(this)
    else
      matchType(fragment.child(start).nodeType) match
        case Some(state) => state.matchFragment(fragment, start + 1, end)
        case None => None

  def inlineContent: Boolean = next.headOption.exists(_.nodeType.isInline)

  def compatible(other: ContentMatch): Boolean = next.exists(edge => other.next.exists(_.nodeType eq edge.nodeType))

  /** The nodes to insert before `after` so that it matches here, and up to a valid end with `toEnd`. */
  def fillBefore(after: Fragment, toEnd: Boolean = false, startIndex: Int = 0): Option[Fragment] =
    val seen = mutable.ArrayBuffer(this)
    def search(state: ContentMatch, types: ArraySeq[NodeType]): Option[Fragment] =
      if state.matchFragment(after, startIndex).exists(!toEnd || _.validEnd) then
        Some(Fragment.from(types.map(_.createAndFill().get)))
      else
        state.next.iterator
          .filter(edge => edge.nodeType.isGeneratable && !seen.contains(edge.next))
          .map { edge =>
            seen += edge.next
            search(edge.next, types :+ edge.nodeType)
          }
          .collectFirst { case Some(found) => found }
    search(this, ArraySeq.empty)

  /** The shortest list of node types that `target` can be wrapped in to fit here. */
  def findWrapping(target: NodeType): Option[ArraySeq[NodeType]] =
    wrapCache.find(_._1 eq target) match
      case Some((_, wrapping)) => wrapping
      case None =>
        val computed = computeWrapping(target)
        wrapCache += target -> computed
        computed

  private def computeWrapping(target: NodeType): Option[ArraySeq[NodeType]] =
    val seen = mutable.Set.empty[String]
    val active = mutable.ArrayBuffer(Active(this, None))
    while active.nonEmpty do
      val current = active.remove(0)
      if current.state.matchType(target).isDefined then return Some(current.types)
      for MatchEdge(nodeType, next) <- current.state.next do
        val opens = !nodeType.isLeaf && !nodeType.hasRequiredAttrs && !seen(nodeType.name)
        if opens && (current.via.isEmpty || next.validEnd) then
          active += Active(nodeType.contentMatch, Some((nodeType, current)))
          seen += nodeType.name
    None

  /** All states, depth first. */
  override def toString: String =
    val seen = mutable.ArrayBuffer.empty[ContentMatch]
    def scan(state: ContentMatch): Unit =
      seen += state
      for edge <- state.next if !seen.contains(edge.next) do scan(edge.next)
    scan(this)
    val lines = seen.zipWithIndex.map { (state, i) =>
      val edges = state.next.map(edge => s"${edge.nodeType.name}->${seen.indexOf(edge.next)}").mkString(", ")
      s"$i${if state.validEnd then "*" else " "} $edges"
    }
    lines.mkString("\n")

object ContentMatch:
  val empty: ContentMatch = new ContentMatch(true)

  def parse(source: String, nodeTypes: Map[String, NodeType]): ContentMatch =
    ExpressionParser(source, nodeTypes).parse() match
      case None => empty
      case Some(expression) =>
        val start = compileToDfa(compileToNfa(expression))
        checkForDeadEnds(start, source)
        start

  private def checkForDeadEnds(start: ContentMatch, source: String): Unit =
    val work = mutable.ArrayBuffer(start)
    var i = 0
    while i < work.length do
      val state = work(i)
      for edge <- state.next if !work.contains(edge.next) do work += edge.next
      if !state.validEnd && !state.next.exists(_.nodeType.isGeneratable) then
        val names = state.next.map(_.nodeType.name).mkString(", ")
        failExpression(
          source,
          s"Only non-generatable nodes ($names) in a required position " +
            "(see https://prosemirror.net/docs/guide/#generatable)"
        )
      i += 1
