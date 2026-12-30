package prosemirror

import scala.annotation.tailrec

final case class DiffEnd(a: Int, b: Int)

/** The first position at which two fragments differ. */
def findDiffStart(a: Fragment, b: Fragment, start: Int = 0): Option[Int] =
  @tailrec def compare(i: Int, pos: Int): Option[Int] =
    if i == a.childCount || i == b.childCount then Option.when(a.childCount != b.childCount)(pos)
    else
      val childA = a.child(i)
      val childB = b.child(i)
      val difference =
        if childA eq childB then None
        else if !childA.sameMarkup(childB) then Some(pos)
        else
          (childA, childB) match
            case (textA: TextNode, textB: TextNode) if textA.text != textB.text =>
              Some(pos + commonStart(textA.text, textB.text))
            case _ if childA.content.size > 0 || childB.content.size > 0 =>
              findDiffStart(childA.content, childB.content, pos + 1)
            case _ => None
      if difference.isDefined then difference else compare(i + 1, pos + childA.nodeSize)
  compare(0, start)

/** The last position at which two fragments differ, in each of them. */
def findDiffEnd(a: Fragment, b: Fragment, endA: Int, endB: Int): Option[DiffEnd] =
  @tailrec def compare(indexA: Int, indexB: Int, posA: Int, posB: Int): Option[DiffEnd] =
    if indexA == 0 || indexB == 0 then Option.when(indexA != indexB)(DiffEnd(posA, posB))
    else
      val childA = a.child(indexA - 1)
      val childB = b.child(indexB - 1)
      val difference =
        if childA eq childB then None
        else if !childA.sameMarkup(childB) then Some(DiffEnd(posA, posB))
        else
          (childA, childB) match
            case (textA: TextNode, textB: TextNode) if textA.text != textB.text =>
              val same = commonEnd(textA.text, textB.text)
              Some(DiffEnd(posA - same, posB - same))
            case _ if childA.content.size > 0 || childB.content.size > 0 =>
              findDiffEnd(childA.content, childB.content, posA - 1, posB - 1)
            case _ => None
      val size = childA.nodeSize
      if difference.isDefined then difference else compare(indexA - 1, indexB - 1, posA - size, posB - size)
  compare(a.childCount, b.childCount, endA, endB)

/** The length of the common start, without half of a surrogate pair at its end. */
private def commonStart(a: String, b: String): Int =
  var i = 0
  while i < a.length && i < b.length && a(i) == b(i) do i += 1
  val splits = i > 0 && i < a.length && i < b.length && a(i - 1).isHighSurrogate && a(i).isLowSurrogate
  if splits then i - 1 else i

private def commonEnd(a: String, b: String): Int =
  var i = 0
  while i < a.length && i < b.length && a(a.length - i - 1) == b(b.length - i - 1) do i += 1
  val split = a.length - i
  val splits = i > 0 && split > 0 && i < b.length && a(split - 1).isHighSurrogate && a(split).isLowSurrogate
  if splits then i - 1 else i
