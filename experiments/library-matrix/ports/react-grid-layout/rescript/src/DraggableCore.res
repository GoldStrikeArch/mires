// react-draggable's DraggableCore for the mouse. The class component's instance is a record that
// lives as long as the component and sees the props of the latest render.
open Page

type data = {node: element, deltaX: float, deltaY: float}
type handler = (event, data) => unit

type props = {
  disabled: bool,
  onStart: handler,
  onDrag: handler,
  onStop: handler,
  cancel?: string,
  scale?: float,
  nodeRef: Page.ref,
  // The handlers of an enclosing DraggableCore are not passed on.
  children: React.element,
}

type instance = {
  mutable props: props,
  mutable last: option<(float, float)>,
  mutable dragging: bool,
  mutable mounted: bool,
}
type listeners = {onMouseDown: event => unit, onMouseUp: event => unit, unbind: element => unit}

let capture = {"capture": true}

let rec matchesUpTo = (element, selector, base) =>
  element->matches(selector) ||
    (element !== base &&
      switch element->parentElement->Null.toOption {
      | Some(parent) => matchesUpTo(parent, selector, base)
      | None => false
      })

let readPoint = (event, node, scale) => {
  let parent = node->offsetParent->Null.getOr(body)
  let (left, top) = if parent === body {
    (0., 0.)
  } else {
    let {left, top} = rectOf(parent)
    (left, top)
  }
  (
    (event->clientX +. parent->scrollLeft -. left) /. scale,
    (event->clientY +. parent->scrollTop -. top) /. scale,
  )
}

let listenersOf = self => {
  let nodeOf = () => self.props.nodeRef.current->Nullable.getOrThrow
  let emit = (handler, event, node, (x, y)) => {
    let (deltaX, deltaY) = switch self.last {
    | Some((lastX, lastY)) => (x -. lastX, y -. lastY)
    | None => (0., 0.)
    }
    handler(event, {node, deltaX, deltaY})
  }
  let point = (event, node) => readPoint(event, node, self.props.scale->Option.getOr(1.))
  let rec onMove = event => {
    let node = nodeOf()
    let at = point(event, node)
    emit(self.props.onDrag, event, node, at)
    if self.mounted {
      self.last = Some(at)
    } else {
      onMouseUp(event)
    }
  }
  and onMouseUp = event =>
    if self.dragging {
      let node = nodeOf()
      emit(self.props.onStop, event, node, point(event, node))
      if self.mounted {
        self.props.nodeRef.current->Nullable.forEach(unbind)
        self.dragging = false
        self.last = None
      }
    }
  and unbind = _node => {
    document->unlisten("mousemove", onMove, capture)
    document->unlisten("mouseup", onMouseUp, capture)
  }
  let onMouseDown = event =>
    if event->button === 0 && !(event->ctrlKey) {
      let node = nodeOf()
      let isCancelled = switch self.props.cancel {
      | Some(selector) => matchesUpTo(event->target, selector, node)
      | None => false
      }
      if !self.props.disabled && !isCancelled {
        let at = point(event, node)
        emit(self.props.onStart, event, node, at)
        if self.mounted {
          self.dragging = true
          self.last = Some(at)
          document->listen("mousemove", onMove, capture)
          document->listen("mouseup", onMouseUp, capture)
        }
      }
    }
  {onMouseDown, onMouseUp, unbind}
}

type mouseProps = {onMouseDown: event => unit, onMouseUp: event => unit}

@react.componentWithProps
let make = (props: props) => {
  let ((self, listeners), _) = React.useState(() => {
    let self = {props, last: None, dragging: false, mounted: false}
    (self, listenersOf(self))
  })
  self.props = props
  React.useLayoutEffect(() => {
    self.mounted = true
    Some(
      () => {
        self.mounted = false
        self.props.nodeRef.current->Nullable.forEach(listeners.unbind)
      },
    )
  }, [])
  let {onMouseDown, onMouseUp} = listeners
  React.cloneElement(React.Children.only(props.children), {onMouseDown, onMouseUp})
}
