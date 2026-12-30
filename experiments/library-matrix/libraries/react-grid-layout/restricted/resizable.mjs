// react-resizable 5.0.0, Resizable: both axes, no locked aspect ratio, handles from a function.
import { React, JsxRuntime } from '../../../node_modules/react-dom/matrix-entry.mjs'
import { DraggableCore } from './draggable-core.mjs'

const { Children, cloneElement, createRef } = React
const { jsx } = JsxRuntime

export class Resizable extends React.Component {
  handleRefs = {}
  lastHandleRect = null
  slack = null
  lastSize = null
  _handlers = {}

  componentWillUnmount() {
    this.resetData()
  }
  resetData() {
    this.lastHandleRect = this.slack = this.lastSize = null
  }
  runConstraints(width, height) {
    const { minConstraints: min, maxConstraints: max } = this.props
    const oldW = width
    const oldH = height
    const [slackW, slackH] = this.slack || [0, 0]
    width += slackW
    height += slackH
    width = Math.max(min[0], width)
    height = Math.max(min[1], height)
    width = Math.min(max[0], width)
    height = Math.min(max[1], height)
    this.slack = [slackW + (oldW - width), slackH + (oldH - height)]
    return [width, height]
  }
  resizeHandler(handlerName, axis) {
    const key = `${handlerName}:${axis}`
    if (this._handlers[key]) return this._handlers[key]
    const isWest = axis[axis.length - 1] === 'w'
    const isNorth = axis[0] === 'n'
    return (this._handlers[key] = (e, { node, deltaX, deltaY }) => {
      if (handlerName === 'onResizeStart') this.resetData()
      const canX = axis !== 'n' && axis !== 's'
      const canY = axis !== 'e' && axis !== 'w'
      if (isWest || isNorth) {
        const rect = node.getBoundingClientRect()
        if (this.lastHandleRect != null) {
          if (isWest) deltaX += rect.left - this.lastHandleRect.left
          if (isNorth) deltaY += rect.top - this.lastHandleRect.top
        }
        this.lastHandleRect = rect
      }
      if (isWest) deltaX = -deltaX
      if (isNorth) deltaY = -deltaY
      const baseW = this.lastSize ? this.lastSize.width : this.props.width
      const baseH = this.lastSize ? this.lastSize.height : this.props.height
      let [width, height] = this.runConstraints(
        baseW + (canX ? deltaX / this.props.transformScale : 0),
        baseH + (canY ? deltaY / this.props.transformScale : 0),
      )
      if (handlerName === 'onResizeStop' && this.lastSize) ({ width, height } = this.lastSize)
      const changed = width !== baseW || height !== baseH
      if (handlerName !== 'onResizeStop') this.lastSize = { width, height }
      if (handlerName !== 'onResize' || changed) this.props[handlerName](e, { node, size: { width, height }, handle: axis })
      if (handlerName === 'onResizeStop') this.resetData()
    })
  }
  renderResizeHandle(axis, ref) {
    const { handle } = this.props
    if (!handle) return jsx('span', { className: `react-resizable-handle react-resizable-handle-${axis}`, ref })
    return handle(axis, ref)
  }
  render() {
    const { children, className, draggableOpts, resizeHandles } = this.props
    const cp = children.props
    const handles = resizeHandles.map((axis) => {
      const ref = this.handleRefs[axis] ?? (this.handleRefs[axis] = createRef())
      return jsx(DraggableCore, {
        ...draggableOpts,
        nodeRef: ref,
        onStop: this.resizeHandler('onResizeStop', axis),
        onStart: this.resizeHandler('onResizeStart', axis),
        onDrag: this.resizeHandler('onResize', axis),
        children: this.renderResizeHandle(axis, ref),
      }, `resizableHandle-${axis}`)
    })
    return cloneElement(children, {
      // The mouse handlers that DraggableCore gives its child.
      onMouseDown: this.props.onMouseDown,
      onMouseUp: this.props.onMouseUp,
      className: `${cp.className ? `${cp.className} ` : ''}${className ? `${className} ` : ''}react-resizable`,
      children: cp.children == null ? handles : [...Children.toArray(cp.children), ...handles],
    })
  }
}
