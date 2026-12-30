package xterm.parser

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer

// Handlers for the two kinds of sequences that carry a string: OSC and DCS.

/** Handlers return whether they handled the sequence; if not, the one registered before is asked. */
type OscHandler = String => Boolean
type DcsHandler = (String, Params) => Boolean

/** Collects the payload for one handler. */
private final class Payload[H](handler: H):
  private val data = StringBuilder()
  private var hitLimit = false

  def start(): Unit =
    data.clear()
    hitLimit = false

  def put(codepoints: Array[Int], start: Int, end: Int): Unit =
    if !hitLimit then
      for i <- start until end do data ++= Character.toString(codepoints(i))
      if data.length > Payload.Limit then
        data.clear()
        hitLimit = true

  /** Runs the handler if the string ended well. */
  def end(success: Boolean, run: (H, String) => Boolean): Boolean =
    val isHandled = !hitLimit && success && run(handler, data.result())
    start()
    isHandled

private object Payload:
  /** Longer payloads are dropped. */
  val Limit = 10_000_000

/** The payloads of the handlers of one sequence, in the order of their registration. */
private final class HandlerChain[H]:
  private val payloads = ArrayBuffer.empty[Payload[H]]

  def add(handler: H): Unit = payloads += Payload(handler)

  def start(): Unit = payloads.foreach(_.start())

  def put(codepoints: Array[Int], start: Int, end: Int): Unit =
    payloads.reverseIterator.foreach(_.put(codepoints, start, end))

  /** Newest handler first; the ones after the first that handles the sequence are told it failed. */
  def end(success: Boolean, run: (H, String) => Boolean): Unit =
    payloads.reverseIterator.foldLeft(success)((isOpen, payload) => !payload.end(isOpen, run) && isOpen)

  def abort(): Unit = end(success = false, (_, _) => false)

/** `OSC id ; payload ST`. */
final class OscParser:
  import OscParser.State

  private val handlers = mutable.HashMap.empty[Int, HandlerChain[OscHandler]]
  private var state = State.Start
  private var id = -1

  private def active = handlers.get(id)

  def register(id: Int, handler: OscHandler): Unit = handlers.getOrElseUpdate(id, HandlerChain()).add(handler)

  def reset(): Unit =
    if state == State.Payload then active.foreach(_.abort())
    id = -1
    state = State.Start

  def start(): Unit =
    reset()
    state = State.Id

  def put(codepoints: Array[Int], start: Int, end: Int): Unit =
    var position = start
    while state == State.Id && position < end do
      val code = codepoints(position)
      position += 1
      if code == ';' then
        state = State.Payload
        active.foreach(_.start())
      else if code >= '0' && code <= '9' then id = Params.appendDigit(id.max(0), code - '0')
      else state = State.Abort
    if state == State.Payload && end > position then active.foreach(_.put(codepoints, position, end))

  def end(success: Boolean): Unit =
    if state == State.Id then active.foreach(_.start())
    if state == State.Id || state == State.Payload then
      active.foreach(_.end(success, (handler, data) => handler(data)))
    id = -1
    state = State.Start

object OscParser:
  private enum State:
    case Start, Id, Payload, Abort

/** `DCS params intermediates final payload ST`. */
final class DcsParser:
  private val handlers = mutable.HashMap.empty[Int, HandlerChain[DcsHandler]]
  private var active = Option.empty[HandlerChain[DcsHandler]]
  private var params = Params()

  def register(identifier: Int, handler: DcsHandler): Unit =
    handlers.getOrElseUpdate(identifier, HandlerChain()).add(handler)

  def reset(): Unit =
    active.foreach(_.abort())
    active = None

  def hook(identifier: Int, params: Params): Unit =
    reset()
    active = handlers.get(identifier)
    for chain <- active do
      this.params = params.copy()
      chain.start()

  def put(codepoints: Array[Int], start: Int, end: Int): Unit = active.foreach(_.put(codepoints, start, end))

  def unhook(success: Boolean): Unit =
    active.foreach(_.end(success, (handler, data) => handler(data, params)))
    active = None
