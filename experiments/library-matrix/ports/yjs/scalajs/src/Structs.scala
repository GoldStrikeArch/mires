// ID, AbstractStruct, GC and Item of yjs/src/structs.
package yjs

import scala.annotation.tailrec
import scala.scalajs.js

final class ID(val client: Int, var clock: Int)

object ID:
  /** compareIDs */
  def same(a: ID, b: ID): Boolean =
    (a eq b) || ((a ne null) && (b ne null) && a.client == b.client && a.clock == b.clock)

abstract class Struct(final val id: ID, final var length: Int):
  def deleted: Boolean

  /** Merges `right` into this struct if they are contiguous. */
  def mergeWith(right: Struct): Boolean

  def write(encoder: Encoder, offset: Int): Unit

  /** The client whose structs must be integrated first, or undefined; then the ids of this struct
    * are resolved.
    */
  def getMissing(transaction: Transaction, store: StructStore): js.UndefOr[Int]

  def integrate(transaction: Transaction, offset: Int): Unit

final class GC(id: ID, length0: Int) extends Struct(id, length0):
  def deleted: Boolean = true

  def mergeWith(right: Struct): Boolean =
    right match
      case right: GC =>
        length += right.length
        true
      case _ => false

  def integrate(transaction: Transaction, offset: Int): Unit =
    if offset > 0 then
      id.clock += offset
      length -= offset
    transaction.doc.store.addStruct(this)

  def write(encoder: Encoder, offset: Int): Unit =
    encoder.write(0)
    encoder.writeVarUint(length - offset)

  def getMissing(transaction: Transaction, store: StructStore): js.UndefOr[Int] = js.undefined

object Item:
  private final val Keep = 1
  private final val Countable = 2
  private final val Deleted = 4
  private final val Marker = 8

  /** Splits `leftItem` at `diff` and returns the right part, which the caller puts into the store. */
  def split(transaction: Transaction, leftItem: Item, diff: Int): Item =
    val client = leftItem.id.client
    val clock = leftItem.id.clock
    val parent = leftItem.parent
    val parentSub = leftItem.parentSub
    val rightItem = Item(
      ID(client, clock + diff), leftItem, ID(client, clock + diff - 1), leftItem.right, leftItem.rightOrigin,
      parent, null, parentSub, leftItem.content.splice(diff)
    )
    if leftItem.deleted then rightItem.markDeleted()
    if leftItem.keep then rightItem.keep = true
    val redone = leftItem.redone
    if redone ne null then rightItem.redone = ID(redone.client, redone.clock + diff)
    // The left item keeps its rightOrigin; changing it would break syncing.
    leftItem.right = rightItem
    val next = rightItem.right
    if next ne null then next.left = rightItem
    transaction.mergeStructs.push(rightItem)
    if (parentSub ne null) && (next eq null) then parent.map(parentSub) = rightItem
    leftItem.length = diff
    rightItem

  @tailrec private def leftmost(item: Item): Item =
    if (item eq null) || (item.left eq null) then item else leftmost(item.left)

/** References that upstream may leave null are null here.
  *
  * @param origin the item that was originally to the left
  * @param rightOrigin the item that was originally to the right
  * @param parent the type that holds the item; until [[getMissing]] resolves it, a decoded item has
  *   `parentId`
  * @param parentSub the key in a map, or null for an element of a list
  */
final class Item(
    id: ID,
    var left: Item,
    var origin: ID,
    var right: Item,
    var rightOrigin: ID,
    var parent: AbstractType,
    private var parentId: ID,
    var parentSub: String,
    var content: Content
) extends Struct(id, content.length):
  import Item.*

  /** Set by an undo manager only. */
  var redone: ID = null
  private var info: Int = if content.isCountable then Countable else 0

  def marker: Boolean = (info & Marker) > 0
  def marker_=(isMarked: Boolean): Unit = if ((info & Marker) > 0) != isMarked then info ^= Marker
  def keep: Boolean = (info & Keep) > 0
  def keep_=(doKeep: Boolean): Unit = if keep != doKeep then info ^= Keep
  def countable: Boolean = (info & Countable) > 0
  def deleted: Boolean = (info & Deleted) > 0
  def markDeleted(): Unit = info |= Deleted

  def lastId: ID = if length == 1 then id else ID(id.client, id.clock + length - 1)

  /** The previous item that is not deleted. */
  def prev: Item =
    var n = left
    while (n ne null) && n.deleted do n = n.left
    n

  def getMissing(transaction: Transaction, store: StructStore): js.UndefOr[Int] =
    val client = id.client
    if (origin ne null) && origin.client != client && origin.clock >= store.getState(origin.client) then
      return origin.client
    if (rightOrigin ne null) && rightOrigin.client != client &&
      rightOrigin.clock >= store.getState(rightOrigin.client)
    then return rightOrigin.client
    if (parentId ne null) && client != parentId.client && parentId.clock >= store.getState(parentId.client) then
      return parentId.client
    // All missing ids are here, now find the items. A neighbour that was collected takes this item
    // with it: without a parent it is integrated as a GC.
    var isCollected = false
    if origin ne null then
      store.getItemCleanEnd(transaction, origin) match
        case item: Item =>
          left = item
          origin = item.lastId
        case _ => isCollected = true
    if rightOrigin ne null then
      store.getItemCleanStart(transaction, rightOrigin) match
        case item: Item =>
          right = item
          rightOrigin = item.id
        case _ => isCollected = true
    if isCollected then parent = null
    else if parentId ne null then
      // The parent has no type any more when it was deleted and collected.
      parent = store.find(parentId) match
        case item: Item =>
          item.content match
            case content: ContentType => content.tpe
            case _ => null
        case _ => null
    else if parent eq null then
      val neighbour = if left ne null then left else right
      if neighbour ne null then
        parent = neighbour.parent
        parentSub = neighbour.parentSub
    parentId = null
    js.undefined

  def integrate(transaction: Transaction, offset: Int): Unit =
    val store = transaction.doc.store
    if offset > 0 then
      id.clock += offset
      val item = store.getItemCleanEnd(transaction, ID(id.client, id.clock - 1)).asInstanceOf[Item]
      this.left = item
      origin = item.lastId
      content = content.splice(offset)
      length -= offset
    val parent = this.parent
    // Without a parent, a GC takes the item's place.
    if parent eq null then GC(id, length).integrate(transaction, 0)
    else
      val parentSub = this.parentSub
      var left = this.left
      var right = this.right
      if (left eq null) && ((right eq null) || (right.left ne null)) || (left ne null) && (left.right ne right) then
        // Set o to the first conflicting item.
        var o =
          if left ne null then left.right
          else if parentSub ne null then leftmost(parent.map.getOrElse(parentSub, null))
          else parent.start
        val conflictingItems = new js.Set[Struct]()
        val itemsBeforeOrigin = new js.Set[Struct]()
        // Let c in conflictingItems, b in itemsBeforeOrigin
        // ***{origin}bbbb{this}{c,b}{c,b}{o}***
        // Note that conflictingItems is a subset of itemsBeforeOrigin
        var searching = true
        while searching && (o ne null) && (o ne right) do
          itemsBeforeOrigin.add(o)
          conflictingItems.add(o)
          val otherOrigin = o.origin
          if ID.same(origin, otherOrigin) then
            // case 1
            if o.id.client < id.client then
              left = o
              conflictingItems.clear()
            else if ID.same(rightOrigin, o.rightOrigin) then
              // Both have the same integration points: the id decides which comes first.
              searching = false
          else if (otherOrigin ne null) && itemsBeforeOrigin.contains(store.find(otherOrigin)) then
            // case 2
            if !conflictingItems.contains(store.find(otherOrigin)) then
              left = o
              conflictingItems.clear()
          else searching = false
          if searching then o = o.right
        this.left = left
      // Reconnect left and right, and update the parent's map or start.
      if left ne null then
        right = left.right
        left.right = this
      else if parentSub ne null then right = leftmost(parent.map.getOrElse(parentSub, null))
      else
        right = parent.start
        parent.start = this
      this.right = right
      if right ne null then right.left = this
      else if parentSub ne null then
        // This is the current value of the key; the one before it goes.
        parent.map(parentSub) = this
        if left ne null then left.delete(transaction)
      if (parentSub eq null) && countable && !deleted then parent.length += length
      store.addStruct(this)
      content.integrate(transaction, this)
      transaction.addChangedType(parent, parentSub)
      val parentItem = parent.item
      if (parentItem ne null) && parentItem.deleted || (parentSub ne null) && (right ne null) then
        // The parent is deleted, or this is not the current value of the key.
        delete(transaction)

  def mergeWith(struct: Struct): Boolean =
    struct match
      case right: Item
          if ID.same(right.origin, lastId) &&
            (this.right eq right) &&
            ID.same(rightOrigin, right.rightOrigin) &&
            id.client == right.id.client &&
            id.clock + length == right.id.clock &&
            deleted == right.deleted &&
            (redone eq null) &&
            (right.redone eq null) &&
            content.mergeWith(right.content) =>
        val searchMarker = parent.searchMarker
        if searchMarker ne null then
          var i = 0
          while i < searchMarker.length do
            val marker = searchMarker(i)
            if marker.p eq right then
              // right is about to be forgotten
              marker.p = this
              if !deleted && countable then marker.index -= length
            i += 1
        if right.keep then keep = true
        val next = right.right
        this.right = next
        if next ne null then next.left = this
        length += right.length
        true
      case _ => false

  def delete(transaction: Transaction): Unit =
    if !deleted then
      if countable && (parentSub eq null) then parent.length -= length
      markDeleted()
      transaction.deleteSet.add(id.client, id.clock, length)
      transaction.addChangedType(parent, parentSub)
      content.delete(transaction)

  def gc(store: StructStore, parentGCd: Boolean): Unit =
    if !deleted then throw new IllegalStateException("only deleted items are collected")
    content.gc(store)
    if parentGCd then store.replaceStruct(this, GC(id, length))
    else content = ContentDeleted(length)

  def write(encoder: Encoder, offset: Int): Unit =
    val origin = if offset > 0 then ID(id.client, id.clock + offset - 1) else this.origin
    val rightOrigin = this.rightOrigin
    val parentSub = this.parentSub
    encoder.write(
      (content.ref & 0x1f) |
        (if origin eq null then 0 else 0x80) |
        (if rightOrigin eq null then 0 else 0x40) |
        (if parentSub eq null then 0 else 0x20)
    )
    if origin ne null then encoder.writeId(origin)
    if rightOrigin ne null then encoder.writeId(rightOrigin)
    if (origin eq null) && (rightOrigin eq null) then
      val parentItem = parent.item
      if parentItem eq null then
        // a root type: write its key
        encoder.writeParentInfo(true)
        encoder.writeVarString(parent.doc.findRootTypeKey(parent))
      else
        encoder.writeParentInfo(false)
        encoder.writeId(parentItem.id)
      if parentSub ne null then encoder.writeVarString(parentSub)
    content.write(encoder, offset)
