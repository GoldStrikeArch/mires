// yjs/src/utils/Doc.js
package yjs

import scala.scalajs.js
import scala.scalajs.js.typedarray.Uint8Array

/** Receives an event; only `update` has arguments: the message and the transaction's origin. */
type Listener = js.Function2[Uint8Array, String, Unit]

final class Doc(val clientID: Int, val scratch: Scratch):
  private val share = new js.Map[String, AbstractType]()
  val store = StructStore()
  val observers = new js.Map[String, js.Array[Listener]]()
  var transaction: Transaction = null
  var transactionCleanups: js.Array[Transaction] = js.Array()

  /** Orders the uses of the search markers. It is global in Yjs; only markers of the same type are
    * compared, so one counter per document gives the same order.
    */
  var searchMarkerTimestamp = 0

  def nextTimestamp(): Int =
    val timestamp = searchMarkerTimestamp
    searchMarkerTimestamp += 1
    timestamp

  def on(name: String, f: Listener): Unit =
    observers.getOrElseUpdate(name, js.Array()).push(f)

  def emit(name: String, update: Uint8Array = null, origin: String = null): Unit =
    val listeners = observers.getOrElse(name, null)
    if listeners ne null then
      var i = 0
      while i < listeners.length do
        listeners(i)(update, origin)
        i += 1

  private def define[T <: AbstractType](name: String, tpe: T): T =
    tpe.integrate(this, null)
    share(name) = tpe
    tpe

  private def wrongType(name: String): Nothing =
    throw new IllegalStateException("Type with the name " + name + " has another constructor")

  def getText(name: String): YText =
    share.getOrElse(name, null) match
      case null => define(name, YText())
      case tpe: YText => tpe
      case _ => wrongType(name)

  def getArray(name: String): YArray =
    share.getOrElse(name, null) match
      case null => define(name, YArray())
      case tpe: YArray => tpe
      case _ => wrongType(name)

  def getMap(name: String): YMap =
    share.getOrElse(name, null) match
      case null => define(name, YMap())
      case tpe: YMap => tpe
      case _ => wrongType(name)

  /** The root type an update names. The program opens every root type before it applies an update. */
  def get(name: String): AbstractType =
    share.getOrElse(name, throw new NoSuchElementException("unknown root type " + name))

  def findRootTypeKey(tpe: AbstractType): String =
    val entries = share.iterator
    while entries.hasNext do
      val (key, value) = entries.next()
      if value eq tpe then return key
    throw new NoSuchElementException("not a root type")
