// react/components/edgeScroll: scrolls the ancestors while the pointer stays near their edges.
package gridlayout

import scala.scalajs.js

private final class Sideways(val element: DomNode, val isRtl: Boolean)

final class EdgeScroll(node: DomNode):
  private val sideways = js.Array[Sideways]()
  private val upright = js.Array[DomNode]()
  private var frame: js.UndefOr[Int] = js.undefined
  private var lastX = 0.0
  private var lastY = 0.0
  private var isRunning = false
  private val step: js.Function0[Unit] = () => scrollOnce()

  collect(node)

  @annotation.tailrec
  private def collect(element: DomNode): Unit =
    val style = Window.getComputedStyle(element)
    if EdgeScroll.scrolls(style.overflowX) then sideways.push(Sideways(element, style.direction == "rtl"))
    if EdgeScroll.scrolls(style.overflowY) then upright.push(element)
    val parent = element.parentElement
    if parent != null then collect(parent)

  private def scrollOnce(): Unit =
    val x = sideways.find(it => it.element.scrollWidth > it.element.clientWidth)
    val y = upright.find(element => element.scrollHeight > element.clientHeight)
    for element <- y do
      val rect = element.getBoundingClientRect()
      val range = element.scrollHeight - element.clientHeight
      val dy = EdgeScroll.axisStep(lastY, rect.top, rect.bottom, element.scrollTop, 0, range)
      if dy != 0 then element.scrollTop += dy
    for it <- x do
      val element = it.element
      val rect = element.getBoundingClientRect()
      val range = element.scrollWidth - element.clientWidth
      val low = if it.isRtl then -range else 0.0
      val high = if it.isRtl then 0.0 else range
      val dx = EdgeScroll.axisStep(lastX, rect.left, rect.right, element.scrollLeft, low, high)
      if dx != 0 then element.scrollLeft += dx
    if isRunning then frame = Window.requestAnimationFrame(step)

  def feed(x: Double, y: Double): Unit =
    lastX = x
    lastY = y
    if !isRunning && (sideways.nonEmpty || upright.nonEmpty) then
      isRunning = true
      frame = Window.requestAnimationFrame(step)

  def stop(): Unit =
    isRunning = false
    frame.foreach(Window.cancelAnimationFrame(_))
    frame = js.undefined

object EdgeScroll:
  private val Threshold = 50
  private val Step = 12.0

  private def scrolls(overflow: String): Boolean = overflow == "auto" || overflow == "scroll"

  private def axisStep(pointer: Double, start: Double, end: Double, scroll: Double, min: Double, max: Double): Double =
    if pointer < start + Threshold && scroll > min then -Step
    else if pointer > end - Threshold && scroll < max then Step
    else 0
