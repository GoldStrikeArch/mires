// Map.js of Immutable.js 5.2.1 for Int values: a persistent hash trie, 32 ways per level. An update
// copies the path to the changed leaf, except for nodes that the map's own `withMutations` session
// created: those carry its owner and change in place. A missing node is null, and a missing value or
// hash is js.undefined, as in the original.
package immutable

import scala.collection.mutable
import scala.scalajs.js

private final val MaxArrayMapSize = 8
private final val MaxBitmapIndexedSize = 16
private final val MinHashArrayMapSize = 8
private final val MinHashCollisionIndexSize = 16

private final class Entry[K](val key: K, var value: Int)

@inline private def fragment(keyHash: Int, shift: Int): Int = (keyHash >>> shift) & Mask

private sealed abstract class Node[K](val owner: Owner):
  @inline final def isEditableBy(owner: Owner): Boolean = (owner ne null) && (owner eq this.owner)

  /** The value of `key`, or undefined. `keyHash` is undefined until a node needs it. */
  def find(shift: Int, keyHash: js.UndefOr[Int], key: K)(using keys: KeyType[K]): js.UndefOr[Int]

  /** Sets `key` to `value`, or removes it when `value` is undefined. Returns this node when nothing
    * changed, and null when nothing is left.
    */
  def update(owner: Owner, shift: Int, keyHash: js.UndefOr[Int], key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using keys: KeyType[K]
  ): Node[K]

  def iterate(fn: js.Function1[Entry[K], Unit]): Unit

/** The leaves of the trie: `isLeafNode`. */
private sealed abstract class LeafNode[K](owner: Owner, val keyHash: Int) extends Node[K](owner)

private object Node:
  /** The position of `key`, or the number of entries. */
  def scan[K](entries: js.Array[Entry[K]], key: K)(using keys: KeyType[K]): Int =
    val length = entries.length
    var idx = 0
    while idx < length && !keys.same(key, entries(idx).key) do idx += 1
    idx

  /** The removal of `ArrayMapNode` and `HashCollisionNode`: the last entry fills the gap. */
  def swapPop[K](entries: js.Array[Entry[K]], idx: Int): Unit =
    val last = entries.pop()
    if idx < entries.length then entries(idx) = last

  /** Whether an update from the current state to `value` changes nothing. */
  inline def isUnchanged[K](exists: Boolean, inline entry: Entry[K], value: js.UndefOr[Int]): Boolean =
    if exists then value.isDefined && entry.value == value.get else value.isEmpty

  def update[K](node: Node[K], owner: Owner, shift: Int, keyHash: Int, key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using KeyType[K]
  ): Node[K] =
    if node ne null then node.update(owner, shift, keyHash, key, value, didChangeSize, didAlter)
    else if value.isEmpty then null
    else
      didAlter.value = true
      didChangeSize.value = true
      ValueNode(owner, keyHash, Entry(key, value.get))

  def merge[K](node: LeafNode[K], owner: Owner, shift: Int, keyHash: Int, entry: Entry[K]): Node[K] =
    node match
      // Only a value node can meet its own hash here.
      case node: ValueNode[K] if node.keyHash == keyHash =>
        HashCollisionNode(owner, keyHash, js.Array(node.entry, entry))
      case _ =>
        val idx1 = fragment(node.keyHash, shift)
        val idx2 = fragment(keyHash, shift)
        val nodes: js.Array[Node[K]] =
          if idx1 == idx2 then js.Array(merge(node, owner, shift + Shift, keyHash, entry))
          else
            val newNode = ValueNode(owner, keyHash, entry)
            if idx1 < idx2 then js.Array(node, newNode) else js.Array(newNode, node)
        BitmapIndexedNode(owner, (1 << idx1) | (1 << idx2), nodes)

  /** Replaces a full array map by a trie, built in place under one owner. */
  def create[K](owner: Owner, entries: js.Array[Entry[K]], key: K, value: Int)(using keys: KeyType[K]): Node[K] =
    val session = if owner eq null then Owner() else owner
    val ignored = Ref()
    var node: Node[K] = ValueNode(session, keys.hash(key), Entry(key, value))
    var i = 0
    while i < entries.length do
      val entry = entries(i)
      node = node.update(session, 0, js.undefined, entry.key, entry.value, ignored, ignored)
      i += 1
    node

  def pack[K](owner: Owner, nodes: js.Array[Node[K]], count: Int, excluding: Int): Node[K] =
    var bitmap = 0
    var packedIdx = 0
    val packed = new js.Array[Node[K]](count)
    var i = 0
    while i < nodes.length do
      val node = nodes(i)
      if (node ne null) && i != excluding then
        bitmap |= 1 << i
        packed(packedIdx) = node
        packedIdx += 1
      i += 1
    BitmapIndexedNode(owner, bitmap, packed)

  def expand[K](owner: Owner, nodes: js.Array[Node[K]], bitmap: Int, including: Int, node: Node[K]): Node[K] =
    var count = 0
    var bits = bitmap
    val expanded = new js.Array[Node[K]](Size)
    var i = 0
    while i < Size do
      if (bits & 1) != 0 then
        expanded(i) = nodes(count)
        count += 1
      else expanded(i) = null
      bits >>>= 1
      i += 1
    expanded(including) = node
    HashArrayMapNode(owner, count + 1, expanded)

  @inline def popCount(bits: Int): Int =
    var x = bits
    x -= (x >> 1) & 0x55555555
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    x = (x + (x >> 4)) & 0x0f0f0f0f
    x += x >> 8
    x += x >> 16
    x & 0x7f

  @inline def setAt[K](nodes: js.Array[Node[K]], idx: Int, node: Node[K], canEdit: Boolean): js.Array[Node[K]] =
    val newNodes = if canEdit then nodes else nodes.jsSlice()
    newNodes(idx) = node
    newNodes

  def spliceIn[K](nodes: js.Array[Node[K]], idx: Int, node: Node[K], canEdit: Boolean): js.Array[Node[K]] =
    val length = nodes.length
    if canEdit && idx == length then
      nodes.push(node)
      nodes
    else
      val newNodes = new js.Array[Node[K]](length + 1)
      var i = 0
      while i < idx do
        newNodes(i) = nodes(i)
        i += 1
      newNodes(idx) = node
      while i < length do
        newNodes(i + 1) = nodes(i)
        i += 1
      newNodes

  def spliceOut[K](nodes: js.Array[Node[K]], idx: Int, canEdit: Boolean): js.Array[Node[K]] =
    val newLength = nodes.length - 1
    if canEdit && idx == newLength then
      nodes.pop()
      nodes
    else
      val newNodes = new js.Array[Node[K]](newLength)
      var i = 0
      while i < idx do
        newNodes(i) = nodes(i)
        i += 1
      while i < newLength do
        newNodes(i) = nodes(i + 1)
        i += 1
      newNodes

private final class ArrayMapNode[K](owner: Owner, entries: js.Array[Entry[K]]) extends Node[K](owner):
  def find(shift: Int, keyHash: js.UndefOr[Int], key: K)(using keys: KeyType[K]): js.UndefOr[Int] =
    val idx = Node.scan(entries, key)
    if idx < entries.length then entries(idx).value else js.undefined

  def update(owner: Owner, shift: Int, keyHash: js.UndefOr[Int], key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using keys: KeyType[K]
  ): Node[K] =
    val length = entries.length
    val idx = Node.scan(entries, key)
    val exists = idx < length
    if Node.isUnchanged(exists, entries(idx), value) then this
    else
      didAlter.value = true
      if value.isEmpty || !exists then didChangeSize.value = true
      if value.isEmpty && length == 1 then null
      else if !exists && length >= MaxArrayMapSize then Node.create(owner, entries, key, value.get)
      else
        val isEditable = isEditableBy(owner)
        val newEntries = if isEditable then entries else entries.jsSlice()
        if value.isEmpty then Node.swapPop(newEntries, idx)
        else if exists then newEntries(idx) = Entry(key, value.get)
        else newEntries.push(Entry(key, value.get))
        if isEditable then this else ArrayMapNode(owner, newEntries)

  def iterate(fn: js.Function1[Entry[K], Unit]): Unit =
    var i = 0
    while i < entries.length do
      fn(entries(i))
      i += 1

private final class BitmapIndexedNode[K](owner: Owner, private var bitmap: Int, private var nodes: js.Array[Node[K]])
    extends Node[K](owner):
  def find(shift: Int, keyHash: js.UndefOr[Int], key: K)(using keys: KeyType[K]): js.UndefOr[Int] =
    val hash = keyHash.getOrElse(keys.hash(key))
    val bit = 1 << fragment(hash, shift)
    if (bitmap & bit) == 0 then js.undefined
    else nodes(Node.popCount(bitmap & (bit - 1))).find(shift + Shift, hash, key)

  def update(owner: Owner, shift: Int, keyHash: js.UndefOr[Int], key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using keys: KeyType[K]
  ): Node[K] =
    val hash = keyHash.getOrElse(keys.hash(key))
    val keyHashFrag = fragment(hash, shift)
    val bit = 1 << keyHashFrag
    val bitmap = this.bitmap
    val exists = (bitmap & bit) != 0
    if !exists && value.isEmpty then this
    else
      val idx = Node.popCount(bitmap & (bit - 1))
      val nodes = this.nodes
      val node = if exists then nodes(idx) else null
      val newNode = Node.update(node, owner, shift + Shift, hash, key, value, didChangeSize, didAlter)
      val length = nodes.length
      if newNode eq node then this
      else if !exists && length >= MaxBitmapIndexedSize then Node.expand(owner, nodes, bitmap, keyHashFrag, newNode)
      else if exists && (newNode eq null) && length == 2 && nodes(idx ^ 1).isInstanceOf[LeafNode[?]] then nodes(idx ^ 1)
      else if exists && length == 1 && newNode.isInstanceOf[LeafNode[?]] then newNode
      else
        val isEditable = isEditableBy(owner)
        val newBitmap = if !exists then bitmap | bit else if newNode eq null then bitmap ^ bit else bitmap
        val newNodes =
          if !exists then Node.spliceIn(nodes, idx, newNode, isEditable)
          else if newNode eq null then Node.spliceOut(nodes, idx, isEditable)
          else Node.setAt(nodes, idx, newNode, isEditable)
        if isEditable then
          this.bitmap = newBitmap
          this.nodes = newNodes
          this
        else BitmapIndexedNode(owner, newBitmap, newNodes)

  def iterate(fn: js.Function1[Entry[K], Unit]): Unit =
    var i = 0
    while i < nodes.length do
      nodes(i).iterate(fn)
      i += 1

private final class HashArrayMapNode[K](owner: Owner, private var count: Int, nodes: js.Array[Node[K]]) extends Node[K](owner):
  def find(shift: Int, keyHash: js.UndefOr[Int], key: K)(using keys: KeyType[K]): js.UndefOr[Int] =
    val hash = keyHash.getOrElse(keys.hash(key))
    val node = nodes(fragment(hash, shift))
    if node ne null then node.find(shift + Shift, hash, key) else js.undefined

  def update(owner: Owner, shift: Int, keyHash: js.UndefOr[Int], key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using keys: KeyType[K]
  ): Node[K] =
    val hash = keyHash.getOrElse(keys.hash(key))
    val idx = fragment(hash, shift)
    val node = nodes(idx)
    if value.isEmpty && (node eq null) then this
    else
      val newNode = Node.update(node, owner, shift + Shift, hash, key, value, didChangeSize, didAlter)
      if newNode eq node then this
      else
        val newCount = if node eq null then count + 1 else if newNode eq null then count - 1 else count
        if newCount < count && newCount < MinHashArrayMapSize then Node.pack(owner, nodes, newCount, idx)
        else
          val isEditable = isEditableBy(owner)
          val newNodes = Node.setAt(nodes, idx, newNode, isEditable)
          if isEditable then
            count = newCount
            this
          else HashArrayMapNode(owner, newCount, newNodes)

  def iterate(fn: js.Function1[Entry[K], Unit]): Unit =
    var i = 0
    while i < nodes.length do
      val node = nodes(i)
      if node ne null then node.iterate(fn)
      i += 1

private final class HashCollisionNode[K](owner: Owner, keyHash: Int, entries: js.Array[Entry[K]]) extends LeafNode[K](owner, keyHash):
  /** Entry positions by secondary hash, built on demand for a large node. */
  private var index: mutable.HashMap[Int, js.Array[Int]] = null

  private def addPosition(key: K, position: Int)(using keys: KeyType[K]): Unit =
    index.getOrElseUpdate(keys.hashCollision(key), js.Array()).push(position)

  /** The position of `key`, or the number of entries. Reads and in-place updates build the index of a
    * large node; a persistent update copies the entries anyway and does not.
    */
  private def positionOf(key: K, buildIndex: Boolean)(using keys: KeyType[K]): Int =
    if (index eq null) && buildIndex && entries.length >= MinHashCollisionIndexSize then
      index = mutable.HashMap()
      var i = 0
      while i < entries.length do
        addPosition(entries(i).key, i)
        i += 1
    if index eq null then Node.scan(entries, key)
    else
      index.get(keys.hashCollision(key)) match
        case None => entries.length
        case Some(positions) =>
          var i = 0
          while i < positions.length && !keys.same(key, entries(positions(i)).key) do i += 1
          if i < positions.length then positions(i) else entries.length

  def find(shift: Int, keyHash: js.UndefOr[Int], key: K)(using keys: KeyType[K]): js.UndefOr[Int] =
    val idx = positionOf(key, true)
    if idx < entries.length then entries(idx).value else js.undefined

  def update(owner: Owner, shift: Int, keyHash: js.UndefOr[Int], key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using keys: KeyType[K]
  ): Node[K] =
    val hash = keyHash.getOrElse(keys.hash(key))
    if hash != this.keyHash then
      if value.isEmpty then this
      else
        didAlter.value = true
        didChangeSize.value = true
        Node.merge(this, owner, shift, hash, Entry(key, value.get))
    else
      val length = entries.length
      val isEditable = isEditableBy(owner)
      val idx = positionOf(key, isEditable)
      val exists = idx < length
      if Node.isUnchanged(exists, entries(idx), value) then this
      else
        didAlter.value = true
        if value.isEmpty || !exists then didChangeSize.value = true
        if value.isEmpty && length == 2 then ValueNode(owner, hash, entries(idx ^ 1))
        else
          val newEntries = if isEditable then entries else entries.jsSlice()
          if value.isEmpty then
            Node.swapPop(newEntries, idx)
            // The removal moved an entry: drop the stale index.
            if isEditable then index = null
          else if exists then newEntries(idx) = Entry(key, value.get)
          else
            newEntries.push(Entry(key, value.get))
            if isEditable && (index ne null) then addPosition(key, length)
          if isEditable then this else HashCollisionNode(owner, hash, newEntries)

  def iterate(fn: js.Function1[Entry[K], Unit]): Unit =
    var i = 0
    while i < entries.length do
      fn(entries(i))
      i += 1

private final class ValueNode[K](owner: Owner, keyHash: Int, val entry: Entry[K]) extends LeafNode[K](owner, keyHash):
  def find(shift: Int, keyHash: js.UndefOr[Int], key: K)(using keys: KeyType[K]): js.UndefOr[Int] =
    if keys.same(key, entry.key) then entry.value else js.undefined

  def update(owner: Owner, shift: Int, keyHash: js.UndefOr[Int], key: K, value: js.UndefOr[Int], didChangeSize: Ref, didAlter: Ref)(
      using keys: KeyType[K]
  ): Node[K] =
    val keyMatch = keys.same(key, entry.key)
    if Node.isUnchanged(keyMatch, entry, value) then this
    else
      didAlter.value = true
      if value.isEmpty then
        didChangeSize.value = true
        null
      else if !keyMatch then
        didChangeSize.value = true
        Node.merge(this, owner, shift, keys.hash(key), Entry(key, value.get))
      else if isEditableBy(owner) then
        entry.value = value.get
        this
      else ValueNode(owner, this.keyHash, Entry(key, value.get))

  def iterate(fn: js.Function1[Entry[K], Unit]): Unit = fn(entry)

final class ImmutableMap[K] private (private var currentSize: Int, private var root: Node[K], private var owner: Owner)(using
    keys: KeyType[K]
):
  private var altered = false

  def size: Int = currentSize

  private def find(key: K): js.UndefOr[Int] =
    if root eq null then js.undefined else root.find(0, js.undefined, key)

  def get(key: K, notSet: Int): Int =
    val value = find(key)
    if value.isDefined then value.get else notSet

  def has(key: K): Boolean = find(key).isDefined
  def set(key: K, value: Int): ImmutableMap[K] = updateMap(key, value)
  def remove(key: K): ImmutableMap[K] = updateMap(key, js.undefined)

  def update(key: K, notSet: Int)(updater: Int => Int): ImmutableMap[K] =
    val value = get(key, notSet)
    val updated = updater(value)
    if updated == value then this else set(key, updated)

  private def updateMap(key: K, value: js.UndefOr[Int]): ImmutableMap[K] =
    if root eq null then
      if value.isEmpty then this else commit(1, ArrayMapNode(owner, js.Array(Entry(key, value.get))))
    else
      val didChangeSize = Ref()
      val didAlter = Ref()
      val newRoot = root.update(owner, 0, js.undefined, key, value, didChangeSize, didAlter)
      if !didAlter.value then this
      else commit(currentSize + (if !didChangeSize.value then 0 else if value.isEmpty then -1 else 1), newRoot)

  private def commit(newSize: Int, newRoot: Node[K]): ImmutableMap[K] =
    if owner ne null then
      currentSize = newSize
      root = newRoot
      altered = true
      this
    else new ImmutableMap(newSize, newRoot, null)

  private def ensureOwner(newOwner: Owner): ImmutableMap[K] =
    if newOwner eq owner then this
    else if newOwner ne null then new ImmutableMap(currentSize, root, newOwner)
    else if currentSize == 0 then ImmutableMap.empty
    else
      owner = null
      altered = false
      this

  def withMutations(fn: ImmutableMap[K] => Unit): ImmutableMap[K] =
    val draft = if owner ne null then this else ensureOwner(Owner())
    fn(draft)
    if draft.altered then draft.ensureOwner(owner) else this

  def foreach(fn: (Int, K) => Unit): Unit =
    if root ne null then root.iterate(entry => fn(entry.value, entry.key))

object ImmutableMap:
  def empty[K](using KeyType[K]): ImmutableMap[K] = new ImmutableMap(0, null, null)
