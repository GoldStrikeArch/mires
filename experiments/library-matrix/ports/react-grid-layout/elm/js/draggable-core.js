import { Children, cloneElement, Component } from 'react'
import { ask } from './ports.js'

// react-draggable's DraggableCore: the listeners of a drag. Elm says which presses start one, and
// keeps the previous point.
const CAPTURE = { capture: true }

const matchesSelectorAndParentsTo = (element, selector, base) => {
  for (let node = element; node; node = node.parentNode) {
    if (typeof node.matches === 'function' && node.matches(selector)) return true
    if (node === base) return false
  }
  return false
}

const pointIn = (event, node, scale) => {
  const { body } = node.ownerDocument
  const parent = node.offsetParent || body
  const { left, top } = parent === body ? { left: 0, top: 0 } : parent.getBoundingClientRect()
  return {
    left: (event.clientX + parent.scrollLeft - left) / scale,
    top: (event.clientY + parent.scrollTop - top) / scale,
  }
}

export class DraggableCore extends Component {
  static defaultProps = { scale: 1 }

  isDragging = false

  onMouseDown = (event) => {
    const { button, ctrlKey } = event
    const { disabled, cancel, nodeRef, onStart, scale } = this.props
    const node = nodeRef.current
    const isCancelled = cancel !== undefined && matchesSelectorAndParentsTo(event.target, cancel, node)
    if (!ask('startsDrag', { button, ctrlKey, isDisabled: disabled, isCancelled })) return
    onStart(event, node, pointIn(event, node, scale))
    this.isDragging = true
    node.ownerDocument.addEventListener('mousemove', this.onMouseMove, CAPTURE)
    node.ownerDocument.addEventListener('mouseup', this.onMouseUp, CAPTURE)
  }
  onMouseMove = (event) => {
    const { nodeRef, onDrag, scale } = this.props
    onDrag(event, nodeRef.current, pointIn(event, nodeRef.current, scale))
  }
  onMouseUp = (event) => {
    if (!this.isDragging) return
    const { nodeRef, onStop, scale } = this.props
    onStop(event, nodeRef.current, pointIn(event, nodeRef.current, scale))
    this.isDragging = false
    this.unbind()
  }
  unbind() {
    document.removeEventListener('mousemove', this.onMouseMove, CAPTURE)
    document.removeEventListener('mouseup', this.onMouseUp, CAPTURE)
  }
  componentWillUnmount() {
    this.unbind()
  }
  render() {
    return cloneElement(Children.only(this.props.children), { onMouseDown: this.onMouseDown, onMouseUp: this.onMouseUp })
  }
}
