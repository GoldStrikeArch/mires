// react-draggable 5.0.0, DraggableCore: mouse only, no `grid`, no user-select styles.
import { React } from '../../../node_modules/react-dom/matrix-entry.mjs'

const isNum = (n) => typeof n === 'number' && !Number.isNaN(n)
const isNode = (t) => typeof t?.nodeType === 'number'
const CAPTURE = { capture: true }
const noop = () => {}

const matchesSelectorAndParentsTo = (el, selector, baseNode) => {
  for (let node = el; node; node = node.parentNode) {
    if (typeof node.matches === 'function' && node.matches(selector)) return true
    if (node === baseNode) return false
  }
  return false
}

export class DraggableCore extends React.Component {
  dragging = false
  lastX = NaN
  lastY = NaN
  mounted = false

  onMouseDown = (e) => {
    if ((typeof e.button === 'number' && e.button !== 0) || e.ctrlKey) return false
    const node = this.props.nodeRef.current
    if (!node || !node.ownerDocument || !node.ownerDocument.body) {
      throw new Error('<DraggableCore> not mounted on DragStart!')
    }
    const doc = node.ownerDocument
    if (this.props.disabled || !isNode(e.target) ||
      (this.props.handle && !matchesSelectorAndParentsTo(e.target, this.props.handle, node)) ||
      (this.props.cancel && matchesSelectorAndParentsTo(e.target, this.props.cancel, node))) return
    const [x, y] = this._readPoint(e, node)
    const isStart = !isNum(this.lastX)
    if (this._callHandler(this.props.onStart, e, node, x, y, isStart ? 0 : x - this.lastX, isStart ? 0 : y - this.lastY) === false || !this.mounted) return
    this.dragging = true
    this.lastX = x
    this.lastY = y
    doc.addEventListener('mousemove', this.handleDrag, CAPTURE)
    doc.addEventListener('mouseup', this.handleDragStop, CAPTURE)
  }
  handleDrag = (e) => this._step(e, false)
  handleDragStop = (e) => {
    if (!this.dragging) return
    return this._step(e, true)
  }
  onMouseUp = (e) => this.handleDragStop(e)

  componentDidMount() {
    this.mounted = true
  }
  componentWillUnmount() {
    this.mounted = false
    const node = this.props.nodeRef.current
    if (!node) return
    this._unbind(node.ownerDocument)
  }
  _readPoint(pt, node) {
    const op = node.offsetParent || node.ownerDocument.body
    const rect = op === op.ownerDocument.body ? null : op.getBoundingClientRect()
    const { scale } = this.props
    return [
      (pt.clientX + op.scrollLeft - (rect ? rect.left : 0)) / scale,
      (pt.clientY + op.scrollTop - (rect ? rect.top : 0)) / scale,
    ]
  }
  _callHandler(fn, e, node, x, y, dx, dy) {
    if (fn === noop) return
    const isStart = !isNum(this.lastX)
    return fn(e, {
      node,
      deltaX: isStart ? 0 : dx,
      deltaY: isStart ? 0 : dy,
      lastX: isStart ? x : this.lastX,
      lastY: isStart ? y : this.lastY,
      x,
      y,
    })
  }
  _unbind(doc) {
    doc.removeEventListener('mousemove', this.handleDrag, CAPTURE)
    doc.removeEventListener('mouseup', this.handleDragStop, CAPTURE)
  }
  _step(e, isStop) {
    const node = this.props.nodeRef.current
    if (!node) throw new Error('<DraggableCore>: Unmounted during event!')
    const [x, y] = this._readPoint(e, node)
    const dx = x - this.lastX
    const dy = y - this.lastY
    if (!isStop) {
      if (this._callHandler(this.props.onDrag, e, node, x, y, dx, dy) === false || !this.mounted) {
        this.handleDragStop(e)
        return
      }
      this.lastX = x
      this.lastY = y
      return
    }
    if (this._callHandler(this.props.onStop, e, node, x, y, dx, dy) === false || !this.mounted) return false
    this._endDrag()
  }
  _endDrag() {
    const node = this.props.nodeRef.current
    if (node) this._unbind(node.ownerDocument)
    this.dragging = false
    this.lastX = NaN
    this.lastY = NaN
  }
  render() {
    return React.cloneElement(React.Children.only(this.props.children), { onMouseDown: this.onMouseDown, onMouseUp: this.onMouseUp })
  }
}
DraggableCore.defaultProps = { disabled: false, onStart: noop, onDrag: noop, onStop: noop, scale: 1 }
