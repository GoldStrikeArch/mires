// react-draggable's DraggableCore, for the mouse.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

final class DragData(val node: DomNode, val deltaX: Double, val deltaY: Double)
type DragHandler = js.Function2[DomEvent, DragData, Unit]

/** The handlers of an enclosing DraggableCore are not passed on. */
trait DraggableCoreProps extends js.Object:
  val disabled: Boolean
  val onStart: DragHandler
  val onDrag: DragHandler
  val onStop: DragHandler
  val cancel: js.UndefOr[String]
  val scale: Double
  val nodeRef: Ref[DomNode | Null]
  val child: Element

/** The class component's instance: it lives as long as the component and sees the latest props. */
private final class Dragging(var props: DraggableCoreProps):
  var isMounted = false
  private var isDragging = false
  private var last: Option[Point] = None

  val onMouseDown: Listener = event =>
    if event.button == 0 && !event.ctrlKey then
      val node = currentNode
      val isCancelled = props.cancel.exists(Dragging.matchesUpTo(event.target, _, node))
      if !props.disabled && !isCancelled then
        val point = pointOf(event, node)
        props.onStart(event, dataAt(point, node))
        if isMounted then
          isDragging = true
          last = Some(point)
          Document.addEventListener("mousemove", onMouseMove, true)
          Document.addEventListener("mouseup", onMouseUp, true)

  private val onMouseMove: Listener = event =>
    val node = currentNode
    val point = pointOf(event, node)
    props.onDrag(event, dataAt(point, node))
    if isMounted then last = Some(point) else release(event)

  val onMouseUp: Listener = release(_)

  private def release(event: DomEvent): Unit =
    if isDragging then
      val node = currentNode
      props.onStop(event, dataAt(pointOf(event, node), node))
      if isMounted then
        unbind()
        isDragging = false
        last = None

  def unbind(): Unit =
    Document.removeEventListener("mousemove", onMouseMove, true)
    Document.removeEventListener("mouseup", onMouseUp, true)

  private def currentNode: DomNode = props.nodeRef.current.nn

  private def dataAt(point: Point, node: DomNode): DragData =
    val from = last.getOrElse(point)
    DragData(node, point.left - from.left, point.top - from.top)

  private def pointOf(event: DomEvent, node: DomNode): Point =
    val parent: DomNode = Option(node.offsetParent).fold(Document.body)(_.nn)
    val rect = Option.when(parent ne Document.body)(parent.getBoundingClientRect())
    Point(
      (event.clientX + parent.scrollLeft - rect.fold(0.0)(_.left)) / props.scale,
      (event.clientY + parent.scrollTop - rect.fold(0.0)(_.top)) / props.scale
    )

private object Dragging:
  @annotation.tailrec
  def matchesUpTo(element: DomNode, selector: String, base: DomNode): Boolean =
    if element.matches(selector) then true
    else if element eq base then false
    else
      val parent = element.parentElement
      if parent == null then false else matchesUpTo(parent, selector, base)

val DraggableCore: Component[DraggableCoreProps] = props =>
  val self = React.useState(() => Dragging(props))._1
  self.props = props
  React.useLayoutEffect(
    () =>
      self.isMounted = true
      val unmount: js.Function0[Unit] = () =>
        self.isMounted = false
        self.unbind()
      unmount
    ,
    js.Array()
  )
  React.cloneElement(
    React.Children.only(props.child), literal(onMouseDown = self.onMouseDown, onMouseUp = self.onMouseUp))
