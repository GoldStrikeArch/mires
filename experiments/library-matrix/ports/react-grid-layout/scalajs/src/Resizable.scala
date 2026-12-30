// react-resizable's Resizable: handles on a child, each one a DraggableCore.
package gridlayout

import scala.collection.mutable
import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal

import JsxRuntime.jsx

enum Phase:
  case Start, Resize, Stop

final class ResizeData(val node: DomNode, val size: Extent, val handle: Handle)
type ResizeHandler = js.Function2[DomEvent, ResizeData, Unit]

/** What every handle's DraggableCore gets. */
final class DraggableOpts(val disabled: Boolean)

trait ResizableProps extends MouseProps:
  val draggableOpts: DraggableOpts
  val className: js.UndefOr[String]
  val width: Double
  val height: Double
  val minConstraints: Extent
  val maxConstraints: Extent
  val onResizeStart: ResizeHandler
  val onResize: ResizeHandler
  val onResizeStop: ResizeHandler
  val transformScale: Double
  val resizeHandles: js.Array[Handle]
  val renderHandle: Option[(Handle, Ref[DomNode | Null]) => Element]
  val child: Element

private final class Resizing(var props: ResizableProps):
  private val refs = mutable.HashMap[Handle, Ref[DomNode | Null]]()
  private val handlers = mutable.HashMap[(Phase, Handle), DragHandler]()
  private var handleRect: Option[DomRect] = None
  private var size: Option[Extent] = None

  // What the constraints have held back so far.
  private var slackW = 0.0
  private var slackH = 0.0

  def reset(): Unit =
    handleRect = None
    size = None
    slackW = 0
    slackH = 0

  private def constrained(width: Double, height: Double): Extent =
    val fitW = math.min(props.maxConstraints.width, math.max(props.minConstraints.width, width + slackW))
    val fitH = math.min(props.maxConstraints.height, math.max(props.minConstraints.height, height + slackH))
    slackW += width - fitW
    slackH += height - fitH
    Extent(fitW, fitH)

  private def resize(phase: Phase, handle: Handle)(event: DomEvent, data: DragData): Unit =
    if phase == Phase.Start then reset()
    var deltaX = data.deltaX
    var deltaY = data.deltaY
    if handle.isWest || handle.isNorth then
      // These handles move with the item's edge.
      val rect = data.node.getBoundingClientRect()
      for last <- handleRect do
        if handle.isWest then deltaX += rect.left - last.left
        if handle.isNorth then deltaY += rect.top - last.top
      handleRect = Some(rect)
    if handle.isWest then deltaX = -deltaX
    if handle.isNorth then deltaY = -deltaY
    val changesWidth = handle != Handle.N && handle != Handle.S
    val changesHeight = handle != Handle.E && handle != Handle.W
    val base = size.getOrElse(Extent(props.width, props.height))
    val next = constrained(
      base.width + (if changesWidth then deltaX / props.transformScale else 0),
      base.height + (if changesHeight then deltaY / props.transformScale else 0)
    )
    phase match
      case Phase.Start =>
        size = Some(next)
        props.onResizeStart(event, ResizeData(data.node, next, handle))
      case Phase.Resize =>
        size = Some(next)
        if next.width != base.width || next.height != base.height then
          props.onResize(event, ResizeData(data.node, next, handle))
      case Phase.Stop =>
        props.onResizeStop(event, ResizeData(data.node, size.getOrElse(next), handle))
        reset()

  private def handlerOf(phase: Phase, handle: Handle): DragHandler =
    handlers.getOrElseUpdate((phase, handle), resize(phase, handle))

  def handleElement(handle: Handle): Element =
    val ref = refs.getOrElseUpdate(handle, React.createRef())
    val child = props.renderHandle match
      case Some(render) => render(handle, ref)
      case None =>
        jsx("span", literal(className = s"react-resizable-handle react-resizable-handle-${handle.code}", ref = ref))
    jsx(
      DraggableCore,
      literal(
        disabled = props.draggableOpts.disabled,
        onStart = handlerOf(Phase.Start, handle),
        onDrag = handlerOf(Phase.Resize, handle),
        onStop = handlerOf(Phase.Stop, handle),
        scale = 1,
        nodeRef = ref,
        child = child
      ),
      s"resizableHandle-${handle.code}"
    )

val Resizable: Component[ResizableProps] = props =>
  val self = React.useState(() => Resizing(props))._1
  self.props = props
  React.useLayoutEffect(
    () =>
      val unmount: js.Function0[Unit] = () => self.reset()
      unmount
    ,
    js.Array()
  )
  val child = props.child
  val handles: js.Array[js.Any] = props.resizeHandles.map(self.handleElement(_))
  React.cloneElement(
    child,
    literal(
      onMouseDown = props.onMouseDown,
      onMouseUp = props.onMouseUp,
      className = classes(child.props.className, props.className, "react-resizable"),
      children = child.props.children.fold(handles)(React.Children.toArray(_).concat(handles))
    )
  )
