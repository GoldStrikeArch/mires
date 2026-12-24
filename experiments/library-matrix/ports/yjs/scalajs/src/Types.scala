// yjs/src/types: AbstractType with its search markers and list and map operations, YText, YArray
// and YMap.
package yjs

import scala.scalajs.js

import yjs.Transaction.transact

/** Remembers the index of an item, so that positions near it are found without a walk from the start
  * of the list.
  */
final class ArraySearchMarker(var p: Item, var index: Int, var timestamp: Int):
  p.marker = true

  def overwrite(p: Item, index: Int, timestamp: Int): Unit =
    this.p.marker = false
    this.p = p
    p.marker = true
    this.index = index
    this.timestamp = timestamp

object ArraySearchMarker:
  private final val MaxSearchMarker = 80

  private def markPosition(doc: Doc, searchMarker: js.Array[ArraySearchMarker], p: Item, index: Int): ArraySearchMarker =
    if searchMarker.length >= MaxSearchMarker then
      // overwrite the oldest marker
      var marker = searchMarker(0)
      var i = 1
      while i < searchMarker.length do
        val b = searchMarker(i)
        if marker.timestamp >= b.timestamp then marker = b
        i += 1
      marker.overwrite(p, index, doc.nextTimestamp())
      marker
    else
      val marker = ArraySearchMarker(p, index, doc.nextTimestamp())
      searchMarker.push(marker)
      marker

  /** A marker at or before `index`, or null for "start from the beginning". */
  def find(yarray: AbstractType, index: Int): ArraySearchMarker =
    val searchMarker = yarray.searchMarker
    if (yarray.start eq null) || index == 0 || (searchMarker eq null) then return null
    val doc = yarray.doc
    var p = yarray.start
    var pindex = 0
    var marker: ArraySearchMarker = null
    if searchMarker.length > 0 then
      // the closest marker
      marker = searchMarker(0)
      var i = 1
      while i < searchMarker.length do
        val b = searchMarker(i)
        if math.abs(index - marker.index) >= math.abs(index - b.index) then marker = b
        i += 1
      p = marker.p
      pindex = marker.index
      marker.timestamp = doc.nextTimestamp()
    // iterate to the right if possible
    var walking = true
    while walking && (p.right ne null) && pindex < index do
      if !p.deleted && p.countable then
        if index < pindex + p.length then walking = false
        else pindex += p.length
      if walking then p = p.right
    // iterate to the left if necessary
    while (p.left ne null) && pindex > index do
      p = p.left
      if !p.deleted && p.countable then pindex -= p.length
    // p must not be mergeable with its left neighbour, or the marker would break
    while (p.left ne null) && p.left.id.client == p.id.client && p.left.id.clock + p.left.length == p.id.clock do
      p = p.left
      if !p.deleted && p.countable then pindex -= p.length
    if (marker ne null) && math.abs(marker.index - pindex) < p.parent.length.toDouble / MaxSearchMarker then
      // adjust the marker
      marker.overwrite(p, pindex, doc.nextTimestamp())
      marker
    else markPosition(doc, searchMarker, p, pindex)

  /** Moves the markers after an insertion (`len` > 0) or a deletion (`len` < 0) at `index`. */
  def updateChanges(searchMarker: js.Array[ArraySearchMarker], index: Int, len: Int): Unit =
    var i = searchMarker.length - 1
    while i >= 0 do
      val m = searchMarker(i)
      var isRemoved = false
      if len > 0 then
        var p = m.p
        p.marker = false
        // go back to an item that counts, so that the positions can be compared
        while (p ne null) && (p.deleted || !p.countable) do
          p = p.left
          if (p ne null) && !p.deleted && p.countable then m.index -= p.length
        if (p eq null) || p.marker then
          // there is no such item, or it has a marker
          searchMarker.splice(i, 1)
          isRemoved = true
        else
          m.p = p
          p.marker = true
      if !isRemoved && (index < m.index || len > 0 && index == m.index) then m.index = math.max(index, m.index + len)
      i -= 1

/** What the observers of a type are told.
  *
  * @param keysChanged the map keys that changed, for a text or a map
  * @param childListChanged whether the characters of a text changed
  */
final class YEvent(
    val target: AbstractType,
    val transaction: Transaction,
    val keysChanged: ParentSubs,
    val childListChanged: Boolean
)

abstract class AbstractType extends Value:
  /** The item that holds this type, or null for a root type. */
  final var item: Item = null
  final var map: js.Map[String, Item] = new js.Map()
  final var start: Item = null
  final var doc: Doc = null
  final var length: Int = 0

  /** Null for a map. */
  def searchMarker: js.Array[ArraySearchMarker]

  def typeRef: Int

  def integrate(doc: Doc, item: Item): Unit =
    this.doc = doc
    this.item = item

  def callObserver(transaction: Transaction, parentSubs: ParentSubs): Unit

  protected final def clearRemoteMarkers(transaction: Transaction): Unit =
    if !transaction.local && (searchMarker ne null) then searchMarker.length = 0

  /** callTypeObservers: records the event under this type and all its parents. */
  protected final def callTypeObservers(transaction: Transaction, event: YEvent): Unit =
    val changedParentTypes = transaction.changedParentTypes
    var tpe = this
    while tpe ne null do
      changedParentTypes.getOrElseUpdate(tpe, js.Array()).push(event)
      tpe = if tpe.item eq null then null else tpe.item.parent

object AbstractType:
  def create(typeRef: Int): AbstractType =
    typeRef match
      case 0 => YArray()
      case 1 => YMap()
      case 2 => YText()
      case _ => throw new IllegalArgumentException("Unexpected type")

  /** Creates the next item of this client and integrates it. */
  def insertItem(
      transaction: Transaction,
      parent: AbstractType,
      left: Item,
      right: Item,
      parentSub: String,
      content: Content
  ): Item =
    val doc = transaction.doc
    val item = Item(
      ID(doc.clientID, doc.store.getState(doc.clientID)),
      left,
      if left eq null then null else left.lastId,
      right,
      if right eq null then null else right.id,
      parent,
      null,
      parentSub,
      content
    )
    item.integrate(transaction, 0)
    item

/** The list operations of AbstractType.js: typeListGet, typeListInsertGenerics, typeListDelete. */
object TypeList:
  /** The element at `position`, or null for undefined. */
  def get(tpe: AbstractType, position: Int): Value =
    var index = position
    val marker = ArraySearchMarker.find(tpe, index)
    var n = tpe.start
    if marker ne null then
      n = marker.p
      index -= marker.index
    while n ne null do
      if !n.deleted && n.countable then
        if index < n.length then return n.content.at(index)
        index -= n.length
      n = n.right
    null

  private def insertAfter(
      transaction: Transaction,
      parent: AbstractType,
      referenceItem: Item,
      content: js.Array[Value]
  ): Unit =
    var left = referenceItem
    val right = if referenceItem eq null then parent.start else referenceItem.right
    var jsonContent = js.Array[Value]()
    var i = 0
    while i < content.length do
      content(i) match
        case c: AbstractType =>
          if jsonContent.length > 0 then
            left = AbstractType.insertItem(transaction, parent, left, right, null, ContentAny(jsonContent))
            jsonContent = js.Array()
          left = AbstractType.insertItem(transaction, parent, left, right, null, ContentType(c))
        case c => jsonContent.push(c)
      i += 1
    if jsonContent.length > 0 then
      AbstractType.insertItem(transaction, parent, left, right, null, ContentAny(jsonContent))

  def insert(transaction: Transaction, parent: AbstractType, startIndex: Int, content: js.Array[Value]): Unit =
    if startIndex > parent.length then throw new IndexOutOfBoundsException("Length exceeded!")
    val searchMarker = parent.searchMarker
    if startIndex == 0 then
      if searchMarker ne null then ArraySearchMarker.updateChanges(searchMarker, 0, content.length)
      insertAfter(transaction, parent, null, content)
    else
      var index = startIndex
      val marker = ArraySearchMarker.find(parent, index)
      var n = parent.start
      if marker ne null then
        n = marker.p
        index -= marker.index
        if index == 0 then
          // the left item that is not deleted, so that index can decrease
          n = n.prev
          if (n ne null) && n.countable && !n.deleted then index += n.length
      var searching = true
      while searching && (n ne null) do
        if !n.deleted && n.countable then
          if index <= n.length then
            if index < n.length then
              // insert in between
              transaction.doc.store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + index))
            searching = false
          else index -= n.length
        if searching then n = n.right
      if searchMarker ne null then ArraySearchMarker.updateChanges(searchMarker, startIndex, content.length)
      insertAfter(transaction, parent, n, content)

  def delete(transaction: Transaction, parent: AbstractType, startIndex: Int, startLength: Int): Unit =
    if startLength > 0 then
      val store = transaction.doc.store
      var index = startIndex
      var length = startLength
      val marker = ArraySearchMarker.find(parent, index)
      var n = parent.start
      if marker ne null then
        n = marker.p
        index -= marker.index
      // find the first item to delete
      while (n ne null) && index > 0 do
        if !n.deleted && n.countable then
          if index < n.length then store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + index))
          index -= n.length
        n = n.right
      // delete items until done
      while length > 0 && (n ne null) do
        if !n.deleted then
          if length < n.length then store.getItemCleanStart(transaction, ID(n.id.client, n.id.clock + length))
          n.delete(transaction)
          length -= n.length
        n = n.right
      if length > 0 then throw new IndexOutOfBoundsException("Length exceeded!")
      val searchMarker = parent.searchMarker
      if searchMarker ne null then ArraySearchMarker.updateChanges(searchMarker, startIndex, -startLength + length)

final class YMap extends AbstractType:
  /** The entries set before the map is part of a document. */
  private var prelimContent = new js.Map[String, Value]()

  def searchMarker: js.Array[ArraySearchMarker] = null

  def typeRef: Int = 1

  override def integrate(doc: Doc, item: Item): Unit =
    super.integrate(doc, item)
    for (key, value) <- prelimContent do set(key, value)
    prelimContent = null

  def callObserver(transaction: Transaction, parentSubs: ParentSubs): Unit =
    callTypeObservers(transaction, YEvent(this, transaction, parentSubs, false))

  def set(key: String, value: Value): Unit =
    if doc eq null then prelimContent(key) = value
    else
      transact(doc) { transaction =>
        val content = value match
          case value: AbstractType => ContentType(value)
          case _ => ContentAny(js.Array(value))
        AbstractType.insertItem(transaction, this, map.getOrElse(key, null), null, key, content)
      }

  def delete(key: String): Unit =
    if doc eq null then prelimContent.delete(key)
    else
      transact(doc) { transaction =>
        val item = map.getOrElse(key, null)
        if item ne null then item.delete(transaction)
      }

  /** The value of `key`, or null for undefined. */
  def get(key: String): Value =
    val item = map.getOrElse(key, null)
    if (item ne null) && !item.deleted then item.content.at(item.length - 1) else null

  def keys: js.Array[String] =
    val keys = js.Array[String]()
    for (key, item) <- map do if !item.deleted then keys.push(key)
    keys

final class YArray extends AbstractType:
  /** The elements inserted before the array is part of a document. */
  private var prelimContent = js.Array[Value]()

  val searchMarker: js.Array[ArraySearchMarker] = js.Array()

  def typeRef: Int = 0

  override def integrate(doc: Doc, item: Item): Unit =
    super.integrate(doc, item)
    insert(0, prelimContent)
    prelimContent = null

  def callObserver(transaction: Transaction, parentSubs: ParentSubs): Unit =
    clearRemoteMarkers(transaction)
    callTypeObservers(transaction, YEvent(this, transaction, null, false))

  def insert(index: Int, content: js.Array[Value]): Unit =
    if doc eq null then
      var i = 0
      while i < content.length do
        prelimContent.splice(index + i, 0, content(i))
        i += 1
    else transact(doc)(transaction => TypeList.insert(transaction, this, index, content))

  def delete(index: Int, length: Int): Unit =
    if doc eq null then prelimContent.splice(index, length)
    else transact(doc)(transaction => TypeList.delete(transaction, this, index, length))

  def get(index: Int): Value = TypeList.get(this, index)

  def mapValues[T](f: js.Function1[Value, T]): js.Array[T] =
    val result = js.Array[T]()
    var n = start
    while n ne null do
      if n.countable && !n.deleted then
        var i = 0
        while i < n.length do
          result.push(f(n.content.at(i)))
          i += 1
      n = n.right
    result

/** A position in a text: between two items, with the number of characters before it. */
private final class ItemTextListPosition(var left: Item, var right: Item, var index: Int):
  def forward(): Unit =
    if !right.deleted then index += right.length
    left = right
    right = right.right

private object ItemTextListPosition:
  private def findNext(transaction: Transaction, pos: ItemTextListPosition, distance: Int): ItemTextListPosition =
    var count = distance
    while (pos.right ne null) && count > 0 do
      val right = pos.right
      if !right.deleted then
        if count < right.length then
          // split right
          transaction.doc.store.getItemCleanStart(transaction, ID(right.id.client, right.id.clock + count))
        pos.index += right.length
        count -= right.length
      pos.left = right
      pos.right = right.right
    pos

  def find(transaction: Transaction, parent: AbstractType, index: Int): ItemTextListPosition =
    val marker = ArraySearchMarker.find(parent, index)
    if marker ne null then
      findNext(transaction, ItemTextListPosition(marker.p.left, marker.p, marker.index), index - marker.index)
    else findNext(transaction, ItemTextListPosition(null, parent.start, 0), index)

private object TypeText:
  /** The walks of minimizeAttributeChanges and insertNegatedAttributes when no attribute is set: past
    * the deleted items.
    */
  private def skipDeleted(pos: ItemTextListPosition): Unit =
    while (pos.right ne null) && pos.right.deleted do pos.forward()

  def insert(transaction: Transaction, parent: YText, pos: ItemTextListPosition, text: String): Unit =
    skipDeleted(pos)
    val content = ContentString(text)
    ArraySearchMarker.updateChanges(parent.searchMarker, pos.index, content.length)
    pos.right = AbstractType.insertItem(transaction, parent, pos.left, pos.right, null, content)
    pos.forward()
    skipDeleted(pos)

  /** cleanupFormattingGap: looks for formatting between `start` and the next visible character. This
    * port has no formatting contents, so it only walks and finds nothing to clean up.
    */
  private def cleanupFormattingGap(start: Item): Int =
    var end = start
    while (end ne null) && (!end.countable || end.deleted) do end = end.right
    var cleanups = 0
    var n = start
    while (n ne null) && (n ne end) do
      if !n.deleted && !n.countable then cleanups += 1
      n = n.right
    cleanups

  def delete(transaction: Transaction, parent: YText, pos: ItemTextListPosition, startLength: Int): Unit =
    var length = startLength
    val start = pos.right
    while length > 0 && (pos.right ne null) do
      val right = pos.right
      if !right.deleted then
        if length < right.length then
          transaction.doc.store.getItemCleanStart(transaction, ID(right.id.client, right.id.clock + length))
        length -= right.length
        right.delete(transaction)
      pos.forward()
    if (start ne null) && cleanupFormattingGap(start) > 0 then throw new IllegalStateException("unexpected formatting")
    ArraySearchMarker.updateChanges(parent.searchMarker, pos.index, -startLength + length)

final class YText extends AbstractType:
  val searchMarker: js.Array[ArraySearchMarker] = js.Array()

  def typeRef: Int = 2

  def callObserver(transaction: Transaction, parentSubs: ParentSubs): Unit =
    clearRemoteMarkers(transaction)
    val keysChanged = new js.Set[String]()
    var childListChanged = false
    for sub <- parentSubs do if sub eq null then childListChanged = true else keysChanged.add(sub)
    callTypeObservers(transaction, YEvent(this, transaction, keysChanged, childListChanged))

  def insert(index: Int, text: String): Unit =
    if text.length > 0 then
      transact(doc) { transaction =>
        TypeText.insert(transaction, this, ItemTextListPosition.find(transaction, this, index), text)
      }

  def delete(index: Int, length: Int): Unit =
    if length > 0 then
      transact(doc) { transaction =>
        TypeText.delete(transaction, this, ItemTextListPosition.find(transaction, this, index), length)
      }

  override def toString: String =
    var str = ""
    var n = start
    while n ne null do
      if !n.deleted && n.countable then
        n.content match
          case content: ContentString => str += content.text
          case _ =>
      n = n.right
    str
