// diff/children.js
package preact

import scala.annotation.tailrec
import scala.collection.mutable.ArrayBuffer

private val noChildren = Array.empty[Option[VNode]]

extension (vnode: VNode)
  /** The children, none before the first diff. */
  def siblings: Array[Option[VNode]] = vnode.children.getOrElse(noChildren)

  /** The first DOM node of the children from `start` on, or of what follows the component. */
  def firstDom(start: Int): Option[DomNode] =
    val children = vnode.siblings
    var index = start
    while index < children.length && !children(index).exists(_.dom.isDefined) do index += 1
    if index < children.length then children(index).flatMap(_.dom)
    else if vnode.isDom then None
    else vnode.domSibling

  def domSibling: Option[DomNode] = vnode.parent.flatMap(_.firstDom(vnode.index + 1))

  def adopt(children: Option[Array[Option[VNode]]]): Unit =
    vnode.children = children
    for case Some(child) <- vnode.siblings do child.parent = Some(vnode)

  /** The vnode of a child; one that is already in use gets a copy. */
  private def fresh: VNode = if vnode.depth > 0 then vnode.duplicate else vnode

def diffChildren(
    parentDom: DomNode, rendered: Child, parent: VNode, oldParent: Option[VNode], context: ContextMap,
    namespace: Namespace, commit: Commit, startDom: Option[DomNode]): Option[DomNode] =
  val oldChildren = oldParent.fold(noChildren)(_.siblings)
  var oldDom = constructNewChildren(parent, rendered, oldChildren, startDom)
  var firstDom: Option[DomNode] = None
  for case (Some(child), index) <- parent.siblings.iterator.zipWithIndex do
    val old = at(oldChildren, child.index)
    child.index = index
    val result = diff(parentDom, child, old, context, namespace, commit, oldDom)
    val oldRef = old.flatMap(_.ref)
    if oldRef != child.ref then
      oldRef.foreach(applyRef(_, None, child, old))
      commit.addRef(child)
    firstDom = firstDom.orElse(child.dom)

    val isInPlace = !child.isDom && child.original != 0 && oldDom.isDefined && oldDom == old.flatMap(_.dom)
    oldDom =
      if child.needsInsertion && !isInPlace then
        insert(child, oldDom, parentDom, isMounting = old.forall(_.original == 0))
      else if !child.isDom then result
      else child.dom.flatMap(_.following)
    for old <- old if old.parent.isDefined do
      old.parent = None
      old.dom = None
    child.needsInsertion = false
    child.isLisCandidate = false
  parent.dom = firstDom
  oldDom

private def at(children: Array[Option[VNode]], index: Int): Option[VNode] =
  if children.indices.contains(index) then children(index) else None

/** Matches the children with the old ones and marks those to insert or move. `skew` follows how far insertions
  * and removals have shifted the old positions.
  */
private def constructNewChildren(
    parent: VNode, rendered: Child, oldChildren: Array[Option[VNode]], startDom: Option[DomNode]): Option[DomNode] =
  val items = rendered match
    case Child.Many(items) => items
    case child => Seq(child)
  val children = Array.fill[Option[VNode]](items.size)(None)
  parent.children = Some(children)
  var remaining = oldChildren.length
  var skew = 0
  var hasMoved = false

  def place(child: VNode, index: Int): Unit =
    children(index) = Some(child)
    val skewedIndex = index + skew
    child.parent = Some(parent)
    child.depth = parent.depth + 1
    val matchingIndex = findMatchingIndex(child, oldChildren, skewedIndex, remaining)
    child.index = matchingIndex
    if matchingIndex != -1 then remaining -= 1
    val old = at(oldChildren, matchingIndex)
    old.foreach(_.isMatched = true)

    if old.forall(_.original == 0) then
      if matchingIndex == -1 then skew += Integer.signum(oldChildren.length - children.length)
      child.needsInsertion = child.isDom
    else
      child.isLisCandidate = true
      val distance = matchingIndex - skewedIndex
      if distance.abs <= 1 then skew += distance
      else
        skew -= distance.sign
        hasMoved = true

  for (item, index) <- items.iterator.zipWithIndex do
    item match
      case Child.Hole =>
      case Child.Text(text) => place(VNode.create(TextNode(text)), index)
      case Child.Many(_) => place(VNode.create(FragmentElement(item)), index)
      case vnode: VNode => place(vnode.fresh, index)
  if hasMoved then markMoves(children)

  var oldDom = startDom
  if remaining > 0 then
    for case Some(old) <- oldChildren if !old.isMatched do
      if old.dom == oldDom then oldDom = old.domSibling
      unmount(old, old)
  oldDom

/** Keeps a longest increasing run of old positions in place; the other matched children move. */
private def markMoves(children: Array[Option[VNode]]): Unit =
  val tails = ArrayBuffer.empty[Int]
  val lengths = children.map:
    case Some(child) if child.isLisCandidate =>
      var low = 0
      var high = tails.size
      while low < high do
        val middle = (low + high) >> 1
        if tails(middle) < child.index then low = middle + 1 else high = middle
      if low == tails.size then tails += child.index else tails(low) = child.index
      low + 1
    case _ => 0
  var length = tails.size
  for index <- children.indices.reverse if lengths(index) != 0 do
    if lengths(index) == length then length -= 1 else children(index).foreach(_.needsInsertion = true)

private def findMatchingIndex(
    child: VNode, oldChildren: Array[Option[VNode]], skewedIndex: Int, remaining: Int): Int =
  def matches(index: Int) = oldChildren(index) match
    case Some(old) => !old.isMatched && old.key == child.key && haveSameType(old.kind, child.kind)
    case None => false
  @tailrec def search(index: Int, step: Int): Int =
    if index < 0 || index >= oldChildren.length then -1
    else if matches(index) then index
    else search(index + step, step)

  val isInRange = oldChildren.indices.contains(skewedIndex)
  if isInRange && (matches(skewedIndex) || oldChildren(skewedIndex).isEmpty && child.key.isEmpty) then skewedIndex
  else
    val isFree = at(oldChildren, skewedIndex).exists(!_.isMatched)
    if remaining > (if isFree then 1 else 0) then
      val before = if skewedIndex > oldChildren.length then oldChildren.length - 1 else skewedIndex - 1
      val found = search(before, -1)
      if found != -1 then found else search((skewedIndex + 1).max(0), 1)
    else -1

private def haveSameType(a: Kind, b: Kind): Boolean = (a, b) match
  case (_: TextNode, _: TextNode) => true
  case (a: Element, b: Element) => a.tag == b.tag
  case (a: ComponentElement[?], b: ComponentElement[?]) => a.component eq b.component
  case _ => false

/** Puts the DOM of the vnode before `before` and returns the node that follows it. */
private def insert(vnode: VNode, before: Option[DomNode], parentDom: DomNode, isMounting: Boolean): Option[DomNode] =
  if !vnode.isDom then
    vnode.siblings.foldLeft(before):
      case (next, None) => next
      case (next, Some(child)) =>
        child.parent = Some(vnode)
        insert(child, next, parentDom, isMounting = false)
  else
    val oldDom = before.filter(_.isAttached).orElse:
      if before.isDefined then vnode.domSibling.filter(_.isAttached) else None
    for dom <- vnode.dom if !firstFrom(oldDom)(!_.isComment).contains(dom) do
      if !isMounting && parentDom.canMove && dom.isAttached then parentDom.moveBefore(dom, oldDom.orNull)
      else parentDom.insertBefore(dom, oldDom.orNull)
    // Comments belong to the server's markup, except those that open a streamed part.
    firstFrom(vnode.dom.flatMap(_.following))(dom => !dom.isComment || dom.data.startsWith("$s"))

@tailrec private def firstFrom(dom: Option[DomNode])(isFound: DomNode => Boolean): Option[DomNode] = dom match
  case Some(node) if !isFound(node) => firstFrom(node.following)(isFound)
  case _ => dom
