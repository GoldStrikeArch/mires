// element/fractionalIndex.ts: keeps the index of every element in line with the array order.

package excalidraw

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.util.{Success, Try}

object Order:
  /** Elements without a valid index, and the positions of the elements that bound them. */
  private final case class Gap(lower: Int, positions: ArraySeq[Int], upper: Int)

  /** An index that bounds a gap, and where it is. */
  private final case class Bound(index: Option[String], position: Int)

  /** Gives a new index to every element whose index does not fit its position. */
  def syncInvalid(elements: ArraySeq[Element]): Unit = assign(generate(elements, invalidGaps(elements)))

  /** Gives new indices to the moved elements only; to every wrong one if that is not enough. */
  def syncMoved(elements: ArraySeq[Element], moved: ElementMap): Unit =
    val indices = Try(generate(elements, movedGaps(elements, moved))).filter: indices =>
      areValid(elements.map(element => indices.get(element.id).fold(element)((_, index) => element.copy(index = Some(index)))))
    indices match
      case Success(indices) => assign(indices)
      case _ => syncInvalid(elements)

  val byIndex: Ordering[Element] = Ordering.fromLessThan: (a, b) =>
    (a.index, b.index) match
      case (Some(x), Some(y)) if x != y => x < y
      case _ => a.id < b.id

  private def indexAt(elements: ArraySeq[Element], position: Int): Option[String] =
    if elements.isDefinedAt(position) then elements(position).index else None

  private def isValid(index: Option[String], predecessor: Option[String], successor: Option[String]): Boolean =
    index.exists(index => predecessor.forall(_ < index) && successor.forall(index < _))

  /** Is `candidate` a tighter lower bound, or a later upper bound? */
  private def isBeyond(candidate: Option[String], bound: Option[String]): Boolean =
    candidate.exists(candidate => bound.forall(candidate > _))

  private def areValid(elements: ArraySeq[Element]): Boolean =
    elements.indices.forall: i =>
      isValid(elements(i).index, indexAt(elements, i - 1), indexAt(elements, i + 1))

  private def movedGaps(elements: ArraySeq[Element], moved: ElementMap): Seq[Gap] =
    def isMoved(position: Int) = elements.isDefinedAt(position) && moved.contains(elements(position).id)
    val gaps = mutable.ArrayBuffer.empty[Gap]
    var position = 0
    while position < elements.length do
      if isMoved(position) then
        val start = position
        while isMoved(position) do position += 1
        gaps += Gap(start - 1, ArraySeq.range(start, position), position)
      else position += 1
    gaps.toSeq

  // The bounds are searched from the last ones that were found.
  private def lowerBound(elements: ArraySeq[Element], last: Int, position: Int): Bound =
    val bound = indexAt(elements, last)
    val candidate = indexAt(elements, position - 1)
    if isBeyond(candidate, bound) then Bound(candidate, position - 1) else Bound(bound, last)

  private def upperBound(elements: ArraySeq[Element], last: Int, position: Int): Bound =
    val bound = indexAt(elements, last)
    @tailrec
    def search(next: Int): Bound =
      if next >= elements.length then Bound(None, next)
      else
        val candidate = indexAt(elements, next)
        if isBeyond(candidate, bound) then Bound(candidate, next) else search(next + 1)
    if bound.isDefined && position < last then Bound(bound, last) else search(last + 1)

  private def invalidGaps(elements: ArraySeq[Element]): Seq[Gap] =
    val gaps = mutable.ArrayBuffer.empty[Gap]
    var lower = Bound(None, -1)
    var upper = Bound(None, 0)
    var position = 0
    def fits(lower: Bound, upper: Bound) = isValid(elements(position).index, lower.index, upper.index)
    while position < elements.length do
      lower = lowerBound(elements, lower.position, position)
      upper = upperBound(elements, upper.position, position)
      if fits(lower, upper) then position += 1
      else
        val start = position
        val first = lower.position
        var isDone = false
        position += 1
        while !isDone && position < elements.length do
          val nextLower = lowerBound(elements, lower.position, position)
          val nextUpper = upperBound(elements, upper.position, position)
          if fits(nextLower, nextUpper) then isDone = true
          else
            lower = nextLower
            upper = nextUpper
            position += 1
        gaps += Gap(first, ArraySeq.range(start, position), upper.position)
    gaps.toSeq

  /** New indices for the elements in the gaps, by id and in the order of the gaps. */
  private def generate(
      elements: ArraySeq[Element],
      gaps: Seq[Gap],
  ): mutable.LinkedHashMap[String, (Element, String)] =
    val indices = mutable.LinkedHashMap.empty[String, (Element, String)]
    for Gap(lower, positions, upper) <- gaps do
      val keys = OrderKey.between(indexAt(elements, lower), indexAt(elements, upper), positions.length)
      for (position, key) <- positions.lazyZip(keys) do
        val element = elements(position)
        indices(element.id) = (element, key)
    indices

  private def assign(indices: mutable.LinkedHashMap[String, (Element, String)]): Unit =
    for (element, index) <- indices.values do element.mutate(Update(index = Some(index)))
