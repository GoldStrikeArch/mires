import { Children, cloneElement, createRef, Component } from 'react'
import { jsx } from 'react/jsx-runtime'
import { DraggableCore } from './draggable-core.js'

// react-resizable's Resizable: a draggable handle for each axis behind the child's own children.
export class Resizable extends Component {
  handles = {}

  handleOf(axis) {
    const existing = this.handles[axis]
    if (existing) return existing
    return (this.handles[axis] = {
      ref: createRef(),
      onStart: (event, node, point) => this.props.onResizeStart(node, axis, point),
      onDrag: (event, node, point) => this.props.onResize(node, axis, point),
      onStop: (event, node, point) => this.props.onResizeStop(node, axis, point),
    })
  }
  render() {
    const { children: child, className, draggableOpts, axes, renderHandle, onMouseDown, onMouseUp } = this.props
    const handles = axes.map((axis) => {
      const { ref, onStart, onDrag, onStop } = this.handleOf(axis)
      return jsx(DraggableCore, { ...draggableOpts, nodeRef: ref, onStart, onDrag, onStop, children: renderHandle(axis, ref) }, `resizableHandle-${axis}`)
    })
    const { children } = child.props
    return cloneElement(child, {
      // The mouse handlers that DraggableCore gives its child.
      onMouseDown,
      onMouseUp,
      className: [child.props.className, className, 'react-resizable'].filter(Boolean).join(' '),
      children: children == null ? handles : [...Children.toArray(children), ...handles],
    })
  }
}
