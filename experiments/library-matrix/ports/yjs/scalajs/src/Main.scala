// Entry of the Scala.js port: the seeded program of libraries/yjs/reference.mjs. The input is read in
// place through an @js.native facade.
package yjs

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel
import scala.scalajs.js.typedarray.Uint8Array

@js.native trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Int = js.native
  val peers: Int = js.native
  val edits: Int = js.native
  val syncEvery: Int = js.native
  val keys: Int = js.native
  val detail: Boolean = js.native

/** mulberry32: a seeded generator of [0, 1). */
final class Mulberry32(private var state: Int):
  def next(): Double =
    state += 0x6d2b79f5
    val s = state
    var t = (s ^ (s >>> 15)) * (1 | s)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val r = t ^ (t >>> 14)
    // the unsigned reading of r
    (if r < 0 then r + 4294967296.0 else r.toDouble) / 4294967296.0

  def below(n: Int): Int = math.floor(next() * n).toInt

object Hash:
  def bytes(initial: Int, bytes: Uint8Array): Int =
    var h = initial
    var i = 0
    while i < bytes.length do
      h = h * 31 + bytes(i)
      i += 1
    h

  def string(initial: Int, s: String): Int =
    var h = initial
    var i = 0
    while i < s.length do
      h = h * 31 + s.charAt(i)
      i += 1
    h

final class LogEntry(val from: Int, val update: Uint8Array)

final class Peer(val doc: Doc, val text: YText, val map: YMap, val list: YArray):
  var cursor = 0
  var seen = 0

/** What the program reads from a document. */
final class Contents(
    val text: String,
    val map: js.Array[(String, Value)],
    val list: js.Array[js.Array[Value]],
    val structs: Int
)

object Program:
  private final val Letters = "etaoinshrdlucmfwypvbgkjqxz      ETAOIN.,;0123456789\n"
  private final val Remote = "remote"

final class Program(input: Input):
  import Program.*

  private val random = Mulberry32(input.seed)
  private val content = Mulberry32(input.seed + input.salt)
  private val keys = input.keys
  private val scratch = Scratch()
  private val log = js.Array[LogEntry]()

  private def word(length: Int): String =
    var s = ""
    var i = 0
    while i < length do
      s += Letters.charAt(content.below(Letters.length))
      i += 1
    s

  private def value(): Value =
    random.below(6) match
      case 0 => NumberValue(content.below(200) - 100)
      case 1 => NumberValue(content.below(1000000) * 1000)
      case 2 => NumberValue(content.below(64) / 8.0 + 0.125)
      case 3 => NumberValue(content.below(1000) / 7.0 + 0.1)
      case 4 => BoolValue(content.below(2) == 1)
      case _ => StringValue(word(3 + random.below(6)))

  private def open(clientID: Int): Peer =
    val doc = Doc(clientID, scratch)
    doc.on("update", (update, origin) => if origin != Remote then log.push(LogEntry(clientID, update)))
    Peer(doc, doc.getText("text"), doc.getMap("map"), doc.getArray("list"))

  private def sync(peer: Peer): Unit =
    while peer.seen < log.length do
      val entry = log(peer.seen)
      if entry.from != peer.doc.clientID then Updates.applyUpdate(peer.doc, entry.update, Remote)
      peer.seen += 1

  private def edit(peer: Peer): Unit =
    val text = peer.text
    val map = peer.map
    val list = peer.list
    val op = random.below(100)
    if op < 50 then
      // Typing at a cursor that sometimes jumps.
      if random.below(12) == 0 || peer.cursor > text.length then peer.cursor = random.below(text.length + 1)
      val typed = word(1 + (if random.below(10) == 0 then random.below(40) else random.below(3)))
      text.insert(peer.cursor, typed)
      peer.cursor += typed.length
    else if op < 62 then
      val length = math.min(text.length, 1 + (if random.below(8) == 0 then random.below(30) else random.below(3)))
      if length > 0 then
        val at = random.below(text.length - length + 1)
        text.delete(at, length)
        peer.cursor = at
    else if op < 72 then
      val key = "key" + random.below(keys)
      map.set(key, value())
    else if op < 75 then map.delete("key" + random.below(keys))
    else if op < 85 then
      Transaction.transact(peer.doc) { _ =>
        val item = YMap()
        list.insert(random.below(list.length + 1), js.Array(item))
        item.set("title", StringValue(word(4 + random.below(12))))
        item.set("done", BoolValue(false))
        val first = NumberValue(content.below(10))
        val second = StringValue(word(3))
        val rank = NumberValue(content.below(5))
        val pinned = BoolValue(content.below(2) == 1)
        val third = ObjectValue(js.Array("rank", "pinned"), js.Array(rank, pinned))
        item.set("tags", ArrayValue(js.Array(first, second, third)))
      }
    else if op < 95 then
      if list.length > 0 then
        val item = list.get(random.below(list.length)).asInstanceOf[YMap]
        if random.below(2) == 0 then
          val done = item.get("done") match
            case done: BoolValue => done.value
            case _ => false
          item.set("done", BoolValue(!done))
        else item.set("title", StringValue(word(4 + random.below(12))))
    else if list.length > 0 then list.delete(random.below(list.length), 1)

  private def read(peer: Peer): Contents =
    var structs = 0
    for (_, items) <- peer.doc.store.clients do structs += items.length
    val keys = peer.map.keys
    keys.sort()
    val map = js.Array[(String, Value)]()
    var i = 0
    while i < keys.length do
      map.push((keys(i), peer.map.get(keys(i))))
      i += 1
    val list = peer.list.mapValues { value =>
      val item = value.asInstanceOf[YMap]
      js.Array(item.get("title"), item.get("done"), item.get("tags"))
    }
    Contents(peer.text.toString, map, list, structs)

  def run(): js.Array[js.Array[Any]] =
    val peers = js.Array[Peer]()
    for i <- 0 until input.peers do peers.push(open(1000 + i * 77))
    val syncEvery = input.syncEvery
    for _ <- 0 until input.edits do
      edit(peers(random.below(peers.length)))
      if random.below(syncEvery) == 0 then sync(peers(random.below(peers.length)))
    for peer <- peers do sync(peer)

    val out = js.Array[js.Array[Any]]()
    var hash = 0
    var bytes = 0
    var i = 0
    while i < log.length do
      val update = log(i).update
      bytes += update.length
      hash = Hash.bytes(hash, update)
      i += 1
    out.push(js.Array[Any](log.length, bytes, hash))
    val reader = open(1)
    Updates.applyUpdate(reader.doc, Updates.encodeStateAsUpdate(peers(0).doc), Remote)
    for peer <- peers.concat(js.Array(reader)) do
      val contents = read(peer)
      val state = Updates.encodeStateAsUpdate(peer.doc)
      out.push(
        js.Array[Any](
          contents.text.length,
          Hash.string(0, contents.text),
          contents.map.length,
          contents.list.length,
          contents.structs,
          state.length,
          Hash.bytes(0, state),
          Hash.bytes(0, Updates.encodeStateVector(peer.doc))
        )
      )
      if input.detail then out.push(detail(contents))
    // What a reconnecting peer with an old copy is sent.
    val late = open(2)
    i = 0
    while i < (log.length >> 1) do
      Updates.applyUpdate(late.doc, log(i).update, Remote)
      i += 1
    val missing = Updates.encodeStateAsUpdate(peers(0).doc, Updates.encodeStateVector(late.doc))
    Updates.applyUpdate(late.doc, missing, Remote)
    out.push(
      js.Array[Any](missing.length, Hash.bytes(0, missing), Hash.bytes(0, Updates.encodeStateAsUpdate(late.doc)))
    )
    out

  private def detail(contents: Contents): js.Array[Any] =
    val map = js.Array[Any]()
    for (key, value) <- contents.map do map.push(js.Array[Any](key, toJS(value)))
    val list = js.Array[Any]()
    for row <- contents.list do
      val values = js.Array[Any]()
      for value <- row do values.push(toJS(value))
      list.push(values)
    js.Array[Any](contents.text, map, list)

  private def toJS(value: Value): Any =
    value match
      case NullValue => null
      case value: BoolValue => value.value
      case value: NumberValue => value.value
      case value: StringValue => value.value
      case value: ArrayValue =>
        val items = js.Array[Any]()
        for item <- value.items do items.push(toJS(item))
        items
      case value: ObjectValue =>
        val result = js.Dictionary.empty[Any]
        for i <- 0 until value.keys.length do result(value.keys(i)) = toJS(value.values(i))
        result
      case _ => js.undefined

object Main:
  @JSExportTopLevel("run")
  def run(input: Input): js.Array[js.Array[Any]] = Program(input).run()
