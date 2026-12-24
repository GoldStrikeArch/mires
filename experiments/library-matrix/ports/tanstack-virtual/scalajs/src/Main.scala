// The "variable" list of the TanStack Virtual documentation and its seeded user, after
// libraries/tanstack-virtual/reference.mjs.
package virtual

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal
import scala.scalajs.js.annotation.JSExportTopLevel

import JsxRuntime.{jsx, jsxs}

final class Mulberry32(seed: Int):
  private var state = seed

  def next(): Double =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = (t ^ (t >>> 14)).toDouble
    (if bits < 0 then bits + 4294967296.0 else bits) / 4294967296.0

  def int(n: Int): Int = (next() * n).toInt

/** `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. */
private def mix(hash: Int, value: Double): Int =
  // The remainder has the sign of the sum, so it takes one step at most to the int range. toInt
  // drops the fraction.
  val exact = hash * 31 + value
  val sum = (if exact < 0 then math.ceil(exact) else math.floor(exact)) % 4294967296.0
  (if sum >= 2147483648.0 then sum - 4294967296.0
   else if sum < -2147483648.0 then sum + 4294967296.0
   else sum).toInt

private final class Handle(var current: Virtualizer | Null = null)

private class ListProps(
    val sizes: Array[Double], val initialCount: Int, val chunk: Int, val height: Double, val overscan: Int,
    val handle: Handle
) extends js.Object

trait Input extends js.Object:
  val seed: Int
  val salt: Int
  val count: Int
  val chunk: Int
  val grows: Int
  val height: Double
  val overscan: Int
  val steps: Int
  val detail: Boolean

private def row(item: VirtualItem): Element =
  jsx("div", literal(
    className = if item.index % 2 != 0 then "odd" else "even",
    style = literal(
      position = "absolute",
      top = 0,
      left = 0,
      width = "100%",
      height = s"${item.size}px",
      transform = s"translateY(${item.start}px)"
    ),
    children = s"Row ${item.index}"
  ), item.index)

private val ListView: Component[ListProps] = props =>
  val sizes = props.sizes
  val chunk = props.chunk
  val parentRef = React.useRef[Node | Null](null)
  val counter = React.useState(() => props.initialCount)
  val setCount = counter._2
  val virtualizer = useVirtualizer(Config(
    count = counter._1,
    getScrollElement = () => parentRef.current,
    estimateSize = index => sizes(index),
    overscan = props.overscan
  ))
  virtualizer.shouldAdjustScrollPositionOnItemSizeChange = (_: VirtualItem, _: Double, _: Virtualizer) => false
  props.handle.current = virtualizer
  val loadMore: js.Function0[Unit] = () => setCount(_ + chunk)
  jsxs("div", literal(
    className = "app",
    children = js.Array(
      jsx("button", literal(`type` = "button", onClick = loadMore, children = "Load more")),
      jsx("div", literal(
        ref = parentRef,
        className = "list",
        style = literal(height = s"${props.height}px", width = "400px", overflow = "auto"),
        children = jsx("div", literal(
          style = literal(height = s"${virtualizer.getTotalSize()}px", width = "100%", position = "relative"),
          children = virtualizer.getVirtualItems().map(row)
        ))
      ))
    )
  ))

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] =
  val count = input.count
  val chunk = input.chunk
  val height = input.height
  val random = Mulberry32(input.seed)
  val content = Mulberry32(input.seed + input.salt)
  val sizes = Array.fill(count + chunk * input.grows)(24 + math.floor(content.next() * 57))
  val handle = Handle()
  val host = Document.createElement("div")
  Document.body.appendChild(host)
  val root = ReactDOMClient.createRoot(host)
  try
    ReactDOM.flushSync(() =>
      root.render(jsx(ListView, ListProps(sizes, count, chunk, height, input.overscan, handle))))
    val out = js.Array[js.Any]()
    val button = host.querySelector("button")
    val list = host.querySelector(".list")
    val virtualizer = handle.current.asInstanceOf[Virtualizer]
    var hash = 0
    var rendered = 0
    var rows = count
    def look(): Unit =
      val items = virtualizer.getVirtualItems()
      rendered += items.length
      items.foreach(item => hash = mix(mix(mix(hash, item.index), item.start), item.size))
    def scrollTo(top: Double): Unit =
      list.scrollTop = top
      list.dispatchEvent(Event("scroll"))
      look()
    look()
    if input.detail then out.push(host.innerHTML)
    for step <- 0 until input.steps do
      val op = random.int(100)
      if op < 35 then
        val reach = virtualizer.getTotalSize() - height - 8
        scrollTo(8 + math.floor(random.next() * reach))
      else if op < 65 then
        val direction = if random.int(2) == 0 then 1 else -1
        for _ <- 0 until 4 + random.int(8) do scrollTo(list.scrollTop + direction * (8 + random.int(120)))
      else if op < 85 then
        val items = virtualizer.getVirtualItems()
        val changes = 1 + random.int(6)
        ReactDOM.flushSync(() =>
          for _ <- 0 until changes do
            val index = items(random.int(items.length)).index
            virtualizer.resizeItem(index, 24 + random.int(120)))
        look()
      else if op < 95 then
        val index = random.int(rows)
        val (offset, align) = virtualizer.getOffsetForIndex(index, Align.fromOrdinal(random.int(4))).get
        hash = mix(hash, align.label.length)
        scrollTo(math.floor(offset))
      else if op < 98 then
        if rows < sizes.length then
          rows += chunk
          ReactDOM.flushSync(() => button.click())
          look()
      else
        ReactDOM.flushSync(() => virtualizer.measure())
        look()
      if input.detail || step % 50 == 49 then
        val items = virtualizer.getVirtualItems()
        out.push(js.Array[js.Any](op, rows, items(0).index, items(items.length - 1).index, virtualizer.getTotalSize(),
          virtualizer.scrollOffset.asInstanceOf[js.Any], list.scrollTop, hash))
      if input.detail then out.push(host.innerHTML)
    out.push(js.Array[js.Any](rendered, hash))
    out
  finally
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
