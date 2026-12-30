// The driver of libraries/preact/app.mjs: it clicks through the app and reports what the DOM shows.
package preact

import scala.scalajs.js
import scala.scalajs.js.annotation.{JSExportTopLevel, JSGlobal, JSName}
import scala.scalajs.js.JSConverters.*

@js.native
trait PageNode extends DomNode:
  val children: PageNodes = js.native
  val childNodes: PageNodes = js.native
  @JSName("firstChild") val firstPageNode: PageNode = js.native
  val nodeName: String = js.native
  val isConnected: Boolean = js.native
  val textContent: String = js.native
  val innerHTML: String = js.native
  def appendChild(node: DomNode): Unit = js.native
  def querySelector(selector: String): PageNode = js.native
  def querySelectorAll(selector: String): PageNodes = js.native
  def click(): Unit = js.native
  def dispatchEvent(event: InputEvent): Boolean = js.native

@js.native
trait PageNodes extends js.Object:
  val length: Int = js.native
  def item(index: Int): PageNode = js.native

trait EventInit extends js.Object:
  val bubbles: Boolean

@js.native
@JSGlobal("Event")
class InputEvent(kind: String, init: EventInit) extends js.Object

@js.native
trait MutationRecord extends js.Object:
  val `type`: String = js.native
  val target: PageNode = js.native
  val addedNodes: PageNodes = js.native
  val removedNodes: PageNodes = js.native
  val attributeName: String = js.native

trait ObserverInit extends js.Object:
  val attributes: Boolean
  val characterData: Boolean
  val childList: Boolean
  val subtree: Boolean

@js.native
@JSGlobal
class MutationObserver(callback: js.Function0[Unit]) extends js.Object:
  def observe(node: DomNode, init: ObserverInit): Unit = js.native
  def takeRecords(): js.Array[MutationRecord] = js.native
  def disconnect(): Unit = js.native

trait Input extends js.Object:
  val seed: Int
  val salt: Int
  val rows: Int
  val depth: Int
  val breadth: Int
  val text: String
  val repeat: Int
  val script: js.Array[String]
  val detail: Boolean

/** Synchronous rendering as `act` in preact/test-utils does it: Preact hands over its flushes, the driver runs
  * them once the event has been dispatched.
  */
object Scheduler:
  private var rerender: Option[() => Unit] = None
  private var effects: Option[() => Unit] = None

  def install(): Unit =
    CurrentHooks.install()
    Options.debounceRendering = flush => rerender = Some(flush)
    Options.requestAnimationFrame = flush => effects = Some(flush)

  def settle(): Unit = rerender.orElse(effects) match
    case None =>
    case Some(flush) =>
      if rerender.isDefined then rerender = None else effects = None
      flush()
      settle()

final class Sample(val node: PageNode, val id: String)

final class Session(input: Input):
  private val sampled = 8
  private val random = Random(input.seed)
  private val host = document.createElement("div").asInstanceOf[PageNode]
  private val root = Root(host)
  private val observer = MutationObserver(() => ())
  private var mounts = 0
  private val out = js.Array[js.Any]()

  private def mount() =
    mounts += 1
    root.render(App(AppProps(input.rows, input.depth, input.breadth, s"mount $mounts")))

  private def clickAny(selector: String) =
    val nodes = host.querySelectorAll(selector)
    if nodes.length > 0 then nodes.item(random.below(nodes.length)).click()

  private def perform(step: String): Unit = step match
    case "select" => clickAny(".col-md-4 a")
    case "remove" => clickAny(".col-md-1 a")
    case "bump" | "toggle" | "fuse" | "retry" => clickAny(s".$step")
    case "type" =>
      val field = host.querySelector("#text")
      field.value += input.text
      field.dispatchEvent(InputEvent("input", new EventInit { val bubbles = true }))
    case "render" => mount()
    case "remount" =>
      root.render(Child.Hole)
      mount()
    case _ => host.querySelector(s"#$step").click()

  private def rows = host.querySelector("tbody").children

  private def sampleRows() =
    val nodes = rows
    Seq.tabulate(sampled.min(nodes.length)): i =>
      val node = nodes.item(i * nodes.length / sampled)
      Sample(node, node.firstPageNode.textContent)

  private def report(before: Seq[Sample]) =
    val nodes = rows
    val kept = before.count(sample => sample.node.isConnected && sample.node.firstPageNode.textContent == sample.id)
    val line = js.Array[js.Any](
      nodes.length, kept, host.querySelectorAll(".danger").length, Journal.entries.size)
    if nodes.length > 0 then
      for index <- Seq(0, nodes.length / 2, nodes.length - 1) do line.push(nodes.item(index).textContent)
    out.push(line)
    if input.detail then out.push(host.innerHTML, observer.takeRecords().map(describe).mkString(" "))

  private def describe(record: MutationRecord) =
    val target = record.target
    record.`type` match
      case "childList" => s"${target.nodeName}+${record.addedNodes.length}-${record.removedNodes.length}"
      case "attributes" => s"${target.nodeName}@${record.attributeName}"
      case _ => s"~${target.data}"

  private def play() =
    mount()
    Scheduler.settle()
    report(Nil)
    for
      _ <- 0 until input.repeat
      step <- input.script
    do
      val before = sampleRows()
      perform(step)
      Scheduler.settle()
      report(before)
    out.push(hashText(0, host.innerHTML))

  private def cleanUp() =
    root.render(Child.Hole)
    Scheduler.settle()
    observer.disconnect()
    host.remove()

  def run(): js.Array[js.Any] =
    document.body.asInstanceOf[PageNode].appendChild(host)
    if input.detail then
      observer.observe(host, new ObserverInit {
        val attributes = true
        val characterData = true
        val childList = true
        val subtree = true
      })
    try play()
    finally cleanUp()
    val journal = Journal.entries
    out.push(js.Array(host.childNodes.length, journal.size, journal.foldLeft(0)(hashText)))
    if input.detail then out.push(journal.toJSArray)
    out

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] =
  Store.seed(input.seed + input.salt, 1 + input.salt)
  Journal.entries.clear()
  Scheduler.install()
  Session(input).run()
