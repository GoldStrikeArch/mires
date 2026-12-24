// List.js of Immutable.js 5.2.1 for Int values: a 32-way trie of fixed depth plus a tail node with
// the last one to 32 values. `origin` and `capacity` are the raw indices of the first value and of the
// end, so shifting and unshifting move the origin. A missing node is null.
package immutable

import scala.scalajs.js

private final val MaxListSize = 1073741824

/** The value of a leaf slot outside the list's bounds, which nothing reads. */
private final val Hole = 0

/** `VNode`: inner nodes hold nodes and leaves hold values. An array may be shorter than 32. */
private sealed abstract class VNode(val owner: Owner):
  @inline final def isEditableBy(owner: Owner): Boolean = (owner ne null) && (owner eq this.owner)
  def isEmpty: Boolean
  def removeBefore(owner: Owner, level: Int, index: Int): VNode
  def removeAfter(owner: Owner, level: Int, index: Int): VNode

private final class Branch(owner: Owner, val children: js.Array[VNode]) extends VNode(owner):
  def isEmpty: Boolean = children.length == 0

  def removeBefore(owner: Owner, level: Int, index: Int): VNode =
    val originIndex = (index >>> level) & Mask
    if (index & ((1 << (level + Shift)) - 1)) == 0 || isEmpty then this
    else if originIndex >= children.length then Branch(owner, js.Array())
    else
      val removingFirst = originIndex == 0
      val oldChild = children(originIndex)
      val newChild = if oldChild eq null then null else oldChild.removeBefore(owner, level - Shift, index)
      if removingFirst && ((newChild eq null) || (newChild eq oldChild)) then this
      else
        val editable = VNode.editableBranch(this, owner)
        var i = 0
        while i < originIndex do
          editable.children(i) = null
          i += 1
        if newChild ne null then editable.children(originIndex) = newChild
        editable

  def removeAfter(owner: Owner, level: Int, index: Int): VNode =
    val sizeIndex = ((index - 1) >>> level) & Mask
    if index == 1 << (level + Shift) || sizeIndex >= children.length then this
    else
      val oldChild = children(sizeIndex)
      val newChild = if oldChild eq null then null else oldChild.removeAfter(owner, level - Shift, index)
      if (newChild eq oldChild) && sizeIndex == children.length - 1 then this
      else
        val editable = VNode.editableBranch(this, owner)
        editable.children.length = sizeIndex + 1
        if newChild ne null then editable.children(sizeIndex) = newChild
        editable

private final class Leaf(owner: Owner, val values: js.Array[Int]) extends VNode(owner):
  def isEmpty: Boolean = values.length == 0

  def removeBefore(owner: Owner, level: Int, index: Int): VNode =
    val originIndex = index & Mask
    if originIndex == 0 || isEmpty then this
    else if originIndex >= values.length then Leaf(owner, js.Array())
    else
      val editable = VNode.editableLeaf(this, owner)
      var i = 0
      while i < originIndex do
        editable.values(i) = Hole
        i += 1
      editable

  def removeAfter(owner: Owner, level: Int, index: Int): VNode =
    val sizeIndex = (index - 1) & Mask
    if index == Size || sizeIndex >= values.length then this
    else
      val editable = VNode.editableLeaf(this, owner)
      editable.values.length = sizeIndex + 1
      editable

private object VNode:
  /** `editableVNode` on an inner level. */
  def editableBranch(node: VNode, owner: Owner): Branch = node match
    case node: Branch => if node.isEditableBy(owner) then node else Branch(owner, node.children.jsSlice())
    case _ => Branch(owner, js.Array())

  /** `editableVNode` on level 0. */
  def editableLeaf(node: VNode, owner: Owner): Leaf = node match
    case node: Leaf => if node.isEditableBy(owner) then node else Leaf(owner, node.values.jsSlice())
    case _ => Leaf(owner, js.Array())

  @inline def childAt(node: VNode, idx: Int): VNode = node match
    case node: Branch if idx < node.children.length => node.children(idx)
    case _ => null

  /** Returns the node itself when it held the value already. */
  def update(node: VNode, owner: Owner, level: Int, index: Int, value: Int, didAlter: Ref): VNode =
    val idx = (index >>> level) & Mask
    if level > 0 then
      val lowerNode = childAt(node, idx)
      val newLowerNode = update(lowerNode, owner, level - Shift, index, value, didAlter)
      if newLowerNode eq lowerNode then node
      else
        val newNode = editableBranch(node, owner)
        put(newNode.children, idx, newLowerNode, null)
        newNode
    else
      node match
        case leaf: Leaf if idx < leaf.values.length && leaf.values(idx) == value => leaf
        case _ =>
          didAlter.value = true
          val newNode = editableLeaf(node, owner)
          put(newNode.values, idx, value, Hole)
          newNode

  @inline def tailOffset(size: Int): Int = if size < Size then 0 else ((size - 1) >>> Shift) << Shift

  def resolveIndex(index: Int, size: Int): Int =
    if index < 0 then Math.max(0, size + index) else Math.min(size, index)

final class ImmutableList private (
    private var origin: Int,
    private var capacity: Int,
    private var level: Int,
    private var root: VNode,
    private var tail: VNode,
    private var owner: Owner
):
  import VNode.{childAt, editableBranch, resolveIndex, tailOffset}

  private var currentSize = capacity - origin
  private var altered = false

  def size: Int = currentSize

  /** `wrapIndex`: a negative index counts from the end. */
  private def wrapIndex(index: Int): Int = if index < 0 then currentSize + index else index

  def get(index: Int, notSet: Int): Int =
    val wrapped = wrapIndex(index)
    if wrapped < 0 || wrapped >= currentSize then notSet
    else
      val rawIndex = wrapped + origin
      listNodeFor(rawIndex) match
        case leaf: Leaf => leaf.values(rawIndex & Mask)
        case _ => notSet

  /** The leaf that holds the raw index, or null for a region without one. */
  private def listNodeFor(rawIndex: Int): VNode =
    if rawIndex >= tailOffset(capacity) then tail
    else if rawIndex >= (1 << (level + Shift)) then null
    else
      var node = root
      var nodeLevel = level
      while (node ne null) && nodeLevel > 0 do
        node = childAt(node, (rawIndex >>> nodeLevel) & Mask)
        nodeLevel -= Shift
      node

  def set(index: Int, value: Int): ImmutableList =
    val wrapped = wrapIndex(index)
    if wrapped >= currentSize || wrapped < 0 then
      withMutations(list =>
        if wrapped < 0 then list.setBounds(wrapped).set(0, value)
        else list.setBounds(0, wrapped + 1).set(wrapped, value)
      )
    else
      val rawIndex = wrapped + origin
      var newTail = tail
      var newRoot = root
      val didAlter = Ref()
      if rawIndex >= tailOffset(capacity) then newTail = VNode.update(newTail, owner, 0, rawIndex, value, didAlter)
      else newRoot = VNode.update(newRoot, owner, level, rawIndex, value, didAlter)
      if !didAlter.value then this
      else if owner ne null then
        root = newRoot
        tail = newTail
        altered = true
        this
      else new ImmutableList(origin, capacity, level, newRoot, newTail, null)

  def push(value: Int): ImmutableList =
    val oldSize = currentSize
    withMutations(list =>
      list.setBounds(0, oldSize + 1)
      list.set(oldSize, value)
    )

  def pop(): ImmutableList = setBounds(0, -1)

  def unshift(value: Int): ImmutableList =
    withMutations(list =>
      list.setBounds(-1)
      list.set(0, value)
    )

  def shift(): ImmutableList = setBounds(1)

  def slice(begin: Int, end: Int): ImmutableList =
    if (begin == 0 || begin <= -currentSize) && end >= currentSize then this
    else setBounds(resolveIndex(begin, currentSize), resolveIndex(end, currentSize))

  private def clear(): ImmutableList =
    if currentSize == 0 then this
    else if owner eq null then ImmutableList.empty
    else
      currentSize = 0
      origin = 0
      capacity = 0
      level = Shift
      root = null
      tail = null
      altered = true
      this

  /** `setListBounds`: moves the start by `begin` and sets the end, relative to the old end when `end` is
    * negative and unchanged when it is undefined.
    */
  private def setBounds(begin: Int, end: js.UndefOr[Int] = js.undefined): ImmutableList =
    val session = if owner ne null then owner else Owner()
    var oldOrigin = origin
    var oldCapacity = capacity
    var newOrigin = oldOrigin + begin
    var newCapacity = if end.isEmpty then oldCapacity else if end.get < 0 then oldCapacity + end.get else oldOrigin + end.get
    // `validateListBoundsRequest`: keep the bounds in the trie's 32-bit range.
    if newCapacity > MaxListSize || newOrigin < -MaxListSize || newCapacity - newOrigin > MaxListSize then
      throw IllegalArgumentException(s"Invalid List size: a List cannot hold more than $MaxListSize (2 ** 30) values.")
    if newOrigin == oldOrigin && newCapacity == oldCapacity then return this

    // If it's going to end after it starts, it's empty.
    if newOrigin >= newCapacity then return clear()

    var newLevel = level
    var newRoot = root

    // A new origin below zero needs a higher root, which shifts every raw index.
    var offsetShift = 0
    while newOrigin + offsetShift < 0 do
      newRoot = Branch(session, if (newRoot ne null) && !newRoot.isEmpty then js.Array(null, newRoot) else js.Array())
      newLevel += Shift
      offsetShift += 1 << newLevel
    if offsetShift != 0 then
      newOrigin += offsetShift
      oldOrigin += offsetShift
      newCapacity += offsetShift
      oldCapacity += offsetShift

    val oldTailOffset = tailOffset(oldCapacity)
    val newTailOffset = tailOffset(newCapacity)

    // A new size might need a higher root. From 2 ** 31 on, a level holds every size.
    while newLevel + Shift < 31 && newTailOffset >= (1 << (newLevel + Shift)) do
      newRoot = Branch(session, if (newRoot ne null) && !newRoot.isEmpty then js.Array(newRoot) else js.Array())
      newLevel += Shift

    // Locate or create the new tail.
    val oldTail = tail
    var newTail =
      if newTailOffset < oldTailOffset then listNodeFor(newCapacity - 1)
      else if newTailOffset > oldTailOffset then Leaf(session, js.Array())
      else oldTail

    // Merge the old tail into the trie.
    if (oldTail ne null) && newTailOffset > oldTailOffset && newOrigin < oldCapacity && !oldTail.isEmpty then
      var node = editableBranch(newRoot, session)
      newRoot = node
      var nodeLevel = newLevel
      while nodeLevel > Shift do
        val idx = (oldTailOffset >>> nodeLevel) & Mask
        val child = editableBranch(childAt(node, idx), session)
        put(node.children, idx, child, null)
        node = child
        nodeLevel -= Shift
      put(node.children, (oldTailOffset >>> Shift) & Mask, oldTail, null)

    // If the size has been reduced, the tail may need a trim.
    if newCapacity < oldCapacity && (newTail ne null) then newTail = newTail.removeAfter(session, 0, newCapacity)

    if newOrigin >= newTailOffset then
      // The new origin is within the tail: no root is needed.
      newOrigin -= newTailOffset
      newCapacity -= newTailOffset
      newLevel = Shift
      newRoot = null
      if newTail ne null then newTail = newTail.removeBefore(session, 0, newOrigin)
    else if newOrigin > oldOrigin || newTailOffset < oldTailOffset then
      // The root has been trimmed: find the top node of what is left.
      offsetShift = 0
      while (newRoot ne null) && ((newOrigin >>> newLevel) & Mask) == newTailOffset >>> newLevel do
        val beginIndex = (newOrigin >>> newLevel) & Mask
        offsetShift += (1 << newLevel) * beginIndex
        newLevel -= Shift
        newRoot = childAt(newRoot, beginIndex)

      // Trim the new sides of the new root.
      if (newRoot ne null) && newOrigin > oldOrigin then
        newRoot = newRoot.removeBefore(session, newLevel, newOrigin - offsetShift)
      if (newRoot ne null) && newTailOffset < oldTailOffset then
        newRoot = newRoot.removeAfter(session, newLevel, newTailOffset - offsetShift)
      newOrigin -= offsetShift
      newCapacity -= offsetShift

    if owner ne null then
      currentSize = newCapacity - newOrigin
      origin = newOrigin
      capacity = newCapacity
      level = newLevel
      root = newRoot
      tail = newTail
      altered = true
      this
    else new ImmutableList(newOrigin, newCapacity, newLevel, newRoot, newTail, null)

  private def ensureOwner(newOwner: Owner): ImmutableList =
    if newOwner eq owner then this
    else if newOwner ne null then new ImmutableList(origin, capacity, level, root, tail, newOwner)
    else if currentSize == 0 then ImmutableList.empty
    else
      owner = null
      altered = false
      this

  def withMutations(fn: ImmutableList => Unit): ImmutableList =
    val draft = if owner ne null then this else ensureOwner(Owner())
    fn(draft)
    if draft.altered then draft.ensureOwner(owner) else this

  /** `iterateList`: a function that returns the next value, and undefined at the end. */
  private def iterator(): js.Function0[js.UndefOr[Int]] =
    val left = origin
    val right = capacity
    val tailPos = tailOffset(right)

    def iterateLeaf(node: VNode, offset: Int): js.Function0[js.UndefOr[Int]] =
      val values = (if offset == tailPos then tail else node) match
        case leaf: Leaf => leaf.values
        case _ => js.Array[Int]()
      var from = if offset > left then 0 else left - offset
      val to = Math.min(right - offset, Size)
      () =>
        if from == to then js.undefined
        else
          val idx = from
          from += 1
          values(idx)

    def iterateNode(node: VNode, level: Int, offset: Int): js.Function0[js.UndefOr[Int]] =
      if level == 0 then iterateLeaf(node, offset)
      else
        var values: js.Function0[js.UndefOr[Int]] = null
        var from = if offset > left then 0 else (left - offset) >> level
        val to = Math.min(((right - offset) >> level) + 1, Size)
        () =>
          var value: js.UndefOr[Int] = if values eq null then js.undefined else values()
          while value.isEmpty && from != to do
            val idx = from
            from += 1
            values = iterateNode(childAt(node, idx), level - Shift, offset + (idx << level))
            value = values()
          value

    iterateNode(root, level, 0)

  def foreach(fn: Int => Unit): Unit =
    val values = iterator()
    var value = values()
    while value.isDefined do
      fn(value.get)
      value = values()

object ImmutableList:
  def empty: ImmutableList = new ImmutableList(0, 0, Shift, null, null, null)
