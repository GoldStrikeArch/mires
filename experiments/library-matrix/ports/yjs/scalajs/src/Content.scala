// The contents of an item: yjs/src/structs/Content*.js.
package yjs

import scala.scalajs.js

abstract class Content:
  /** The number the format gives this kind of content. */
  def ref: Int
  def length: Int
  def isCountable: Boolean

  /** `getContent()[index]` */
  def at(index: Int): Value

  /** Cuts this content at `offset` and returns the right part. */
  def splice(offset: Int): Content

  /** Appends `right` if it is of the same kind and that kind can be merged. */
  def mergeWith(right: Content): Boolean

  def integrate(transaction: Transaction, item: Item): Unit = ()

  def delete(transaction: Transaction): Unit = ()

  def gc(store: StructStore): Unit = ()

  def write(encoder: Encoder, offset: Int): Unit

final class ContentString(private var str: String) extends Content:
  def text: String = str
  def ref: Int = 4
  def length: Int = str.length
  def isCountable: Boolean = true

  def at(index: Int): Value = StringValue(str.substring(index, index + 1))

  def splice(offset: Int): Content =
    val right = ContentString(str.substring(offset))
    str = str.substring(0, offset)
    if Character.isHighSurrogate(str.charAt(offset - 1)) then
      // The split went through a surrogate pair: replace both halves with U+FFFD.
      str = str.substring(0, offset - 1) + "\ufffd"
      right.str = "\ufffd" + right.str.substring(1)
    right

  def mergeWith(right: Content): Boolean =
    right match
      case right: ContentString =>
        str += right.str
        true
      case _ => false

  def write(encoder: Encoder, offset: Int): Unit =
    encoder.writeVarString(if offset == 0 then str else str.substring(offset))

final class ContentAny(private var arr: js.Array[Value]) extends Content:
  def ref: Int = 8
  def length: Int = arr.length
  def isCountable: Boolean = true

  def at(index: Int): Value = arr(index)

  def splice(offset: Int): Content =
    val right = ContentAny(arr.jsSlice(offset))
    arr = arr.jsSlice(0, offset)
    right

  def mergeWith(right: Content): Boolean =
    right match
      case right: ContentAny =>
        arr = arr.concat(right.arr)
        true
      case _ => false

  def write(encoder: Encoder, offset: Int): Unit =
    val length = arr.length
    encoder.writeVarUint(length - offset)
    var i = offset
    while i < length do
      encoder.writeAny(arr(i))
      i += 1

final class ContentDeleted(private var len: Int) extends Content:
  def ref: Int = 1
  def length: Int = len
  def isCountable: Boolean = false

  def at(index: Int): Value = UndefinedValue

  def splice(offset: Int): Content =
    val right = ContentDeleted(len - offset)
    len = offset
    right

  def mergeWith(right: Content): Boolean =
    right match
      case right: ContentDeleted =>
        len += right.len
        true
      case _ => false

  override def integrate(transaction: Transaction, item: Item): Unit =
    transaction.deleteSet.add(item.id.client, item.id.clock, len)
    item.markDeleted()

  def write(encoder: Encoder, offset: Int): Unit = encoder.writeVarUint(len - offset)

final class ContentType(val tpe: AbstractType) extends Content:
  def ref: Int = 7
  def length: Int = 1
  def isCountable: Boolean = true

  def at(index: Int): Value = tpe

  def splice(offset: Int): Content = throw new UnsupportedOperationException("a shared type cannot be split")

  def mergeWith(right: Content): Boolean = false

  override def integrate(transaction: Transaction, item: Item): Unit = tpe.integrate(transaction.doc, item)

  override def delete(transaction: Transaction): Unit =
    var item = tpe.start
    while item ne null do
      deleteChild(transaction, item)
      item = item.right
    for (_, item) <- tpe.map do deleteChild(transaction, item)
    transaction.changed.delete(tpe)

  private def deleteChild(transaction: Transaction, item: Item): Unit =
    if !item.deleted then item.delete(transaction)
    else if item.id.clock < transaction.beforeClock(item.id.client) then
      // It is deleted already and not in the transaction's delete set, but it is collected with its
      // parent, so it may have to be merged.
      transaction.mergeStructs.push(item)

  override def gc(store: StructStore): Unit =
    var item = tpe.start
    while item ne null do
      item.gc(store, true)
      item = item.right
    tpe.start = null
    for (_, last) <- tpe.map do
      item = last
      while item ne null do
        item.gc(store, true)
        item = item.left
    tpe.map = new js.Map()

  def write(encoder: Encoder, offset: Int): Unit = encoder.writeVarUint(tpe.typeRef)

object Content:
  def read(decoder: Decoder, info: Int): Content =
    info & 0x1f match
      case 1 => ContentDeleted(decoder.readVarUint())
      case 4 => ContentString(decoder.readVarString())
      case 7 => ContentType(AbstractType.create(decoder.readVarUint()))
      case 8 =>
        val length = decoder.readVarUint()
        val arr = js.Array[Value]()
        var i = 0
        while i < length do
          arr.push(decoder.readAny())
          i += 1
        ContentAny(arr)
      case _ => throw new IllegalArgumentException("Unexpected content")
