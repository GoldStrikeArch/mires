// src/react/components/GridItem.tsx without dropping, transfer and touch.
import { React, JsxRuntime } from '../../../node_modules/react-dom/matrix-entry.mjs'
import { applyPositionConstraints, applySizeConstraints, mirrorHandleAxis, resizeItemInDirection } from '../../../node_modules/react-grid-layout/dist/chunk-UACNJJSA.mjs'
import { calcGridColWidth, calcGridItemPosition, calcGridItemWHPx, calcWHRaw, calcXYRaw, clamp } from '../../../node_modules/react-grid-layout/dist/chunk-UV44HGRF.mjs'
import { DraggableCore } from './draggable-core.mjs'
import { createEdgeScrollController } from './edge-scroll.mjs'
import { Resizable } from './resizable.mjs'

const { Children, cloneElement, memo, useEffect, useLayoutEffect, useMemo, useRef, useState } = React
const { jsx } = JsxRuntime

export const cx = (...names) => names.filter(Boolean).join(' ')
const ZERO_POSITION = { top: 0, left: 0, width: 0, height: 0 }
const HANDLE_LABELS = {
  n: 'Resize north', s: 'Resize south', e: 'Resize east', w: 'Resize west',
  ne: 'Resize northeast', nw: 'Resize northwest', se: 'Resize southeast', sw: 'Resize southwest',
}
const resizeKeyDelta = (key, axis) => {
  if (key === 'ArrowRight') return [axis.includes('e') ? 1 : axis.includes('w') ? -1 : 0, 0]
  if (key === 'ArrowLeft') return [axis.includes('e') ? -1 : axis.includes('w') ? 1 : 0, 0]
  if (key === 'ArrowDown') return [0, axis.includes('s') ? 1 : axis.includes('n') ? -1 : 0]
  if (key === 'ArrowUp') return [0, axis.includes('s') ? -1 : axis.includes('n') ? 1 : 0]
  return [0, 0]
}
// Every style a strategy returns is a string, so upstream's unit table has nothing to add.
const paintStyle = (node, style, tracked) => {
  const target = node.style
  for (const key of tracked) if (style[key] == null) target[key] = ''
  for (const [key, value] of Object.entries(style)) {
    if (value == null) continue
    tracked.add(key)
    target[key] = value
  }
}

const GridItemInner = (props) => {
  const {
    children, isDraggable, isResizable, isBounded, static: isStatic, transformScale, positionStrategy, cssTransforms, dragThreshold = 0,
    className = '', x, y, w, h, minW = 1, maxW = Infinity, minH = 1, maxH = Infinity, i, constraints, layout,
    onDragStart: onDragStartProp, onDrag: onDragProp, onDragStop: onDragStopProp,
    cols, containerWidth, margin, rowHeight, maxRows,
  } = props
  const [dragging, setDragging] = useState(false)
  const [resizing, setResizing] = useState(false)
  const elementRef = useRef(null)
  const dragPositionRef = useRef({ left: 0, top: 0 })
  const resizePositionRef = useRef(ZERO_POSITION)
  const paintedRef = useRef(null)
  const pendingRef = useRef(null)
  const edgeScrollRef = useRef(null)
  const stopEdgeScroll = () => {
    edgeScrollRef.current?.stop()
    edgeScrollRef.current = null
  }
  useEffect(() => stopEdgeScroll, [])
  const layoutItem = props.layoutItem ?? { i, x, y, w, h, minW, maxW, minH, maxH }
  const constraintContext = (node) => ({
    cols, maxRows, containerWidth, rowHeight, margin, layout,
    get containerHeight() {
      return node?.offsetParent?.clientHeight ?? 0
    },
  })
  const constrainedXY = (top, left) => {
    const raw = calcXYRaw(props, top, left, w)
    return applyPositionConstraints(constraints, layoutItem, raw.x, raw.y, constraintContext())
  }
  const positionOf = (drag, resize) => calcGridItemPosition(props, x, y, w, h, drag, resize)
  const paint = (drag, resize) => {
    if (!elementRef.current) return
    const live = positionStrategy.calcStyle(positionOf(drag, resize))
    paintStyle(elementRef.current, live, (paintedRef.current ??= new Set()))
  }

  const onDragStart = (e, { node }) => {
    const { offsetParent } = node
    if (!onDragStartProp || !offsetParent) return
    const parent = offsetParent.getBoundingClientRect()
    const rect = node.getBoundingClientRect()
    let { left, top } = rect
    if (positionStrategy.calcDragPosition) {
      ({ left, top } = positionStrategy.calcDragPosition(e.clientX, e.clientY, e.clientX - rect.left, e.clientY - rect.top))
    } else {
      left /= transformScale
      top /= transformScale
    }
    const { clientLeft: borderLeft, clientTop: borderTop } = offsetParent
    const newPosition = {
      left: left - parent.left / transformScale + offsetParent.scrollLeft - borderLeft,
      top: top - parent.top / transformScale + offsetParent.scrollTop - borderTop,
    }
    dragPositionRef.current = newPosition
    stopEdgeScroll()
    edgeScrollRef.current = createEdgeScrollController(node)
    setDragging(true)
    if (dragThreshold > 0) {
      pendingRef.current = { x: e.clientX, y: e.clientY, dx: 0, dy: 0 }
      return
    }
    const { x: newX, y: newY } = constrainedXY(newPosition.top, newPosition.left)
    onDragStartProp(i, newX, newY, { e, node })
  }
  const onDrag = (e, { node, deltaX, deltaY }) => {
    if (!onDragProp || !dragging) return
    const pending = pendingRef.current
    let moveX = deltaX
    let moveY = deltaY
    if (pending) {
      pending.dx += deltaX
      pending.dy += deltaY
      const travelled = Math.hypot(e.clientX - pending.x, e.clientY - pending.y)
      if (travelled < dragThreshold) return
      pendingRef.current = null
      moveX = pending.dx
      moveY = pending.dy
      const { left, top } = positionOf(null, null)
      dragPositionRef.current = { left, top }
      const start = constrainedXY(top, left)
      onDragStartProp?.(i, start.x, start.y, { e, node })
    }
    edgeScrollRef.current?.feed(e.clientX, e.clientY)
    let top = dragPositionRef.current.top + moveY
    let left = dragPositionRef.current.left + moveX
    if (isBounded && node.offsetParent) {
      const hPx = calcGridItemWHPx(h, rowHeight, margin[1])
      top = clamp(top, 0, node.offsetParent.clientHeight - hPx)
      const wPx = calcGridItemWHPx(w, calcGridColWidth(props), margin[0])
      left = clamp(left, 0, containerWidth - wPx)
    }
    const newPosition = { top, left }
    dragPositionRef.current = newPosition
    paint(newPosition, null)
    const { x: newX, y: newY } = constrainedXY(top, left)
    onDragProp(i, newX, newY, { e, node })
  }
  const onDragStop = (e, { node }) => {
    stopEdgeScroll()
    if (!onDragStopProp || !dragging) return
    const wasPending = pendingRef.current !== null
    pendingRef.current = null
    const { left, top } = dragPositionRef.current
    setDragging(false)
    dragPositionRef.current = { left: 0, top: 0 }
    if (wasPending) return
    const { x: newX, y: newY } = constrainedXY(top, left)
    onDragStopProp(i, newX, newY, { e, node })
  }
  const resizeEvent = (handler, before, live = false) => (e, { node, size, handle: axis }) => {
    before?.()
    if (!handler) return
    const logicalHandle = props.direction === 'rtl' ? mirrorHandleAxis(axis) : axis
    const updatedSize = resizeItemInDirection(axis, positionOf(null, null), size, containerWidth)
    resizePositionRef.current = updatedSize
    if (live && resizing) paint(null, updatedSize)
    const raw = calcWHRaw(props, updatedSize.width, updatedSize.height)
    const { w: newW, h: newH } = applySizeConstraints(constraints, layoutItem, raw.w, raw.h, logicalHandle, constraintContext(node))
    handler(i, newW, newH, { e: e.nativeEvent ?? e, node, handle: logicalHandle })
  }

  const pos = positionOf(dragging && !pendingRef.current ? dragPositionRef.current : null, resizing ? resizePositionRef.current : null)
  useLayoutEffect(() => {
    if (!dragging) return
    if (!edgeScrollRef.current && elementRef.current) edgeScrollRef.current = createEdgeScrollController(elementRef.current)
  }, [dragging])
  useLayoutEffect(() => {
    const tracked = paintedRef.current
    if (!tracked || !elementRef.current) return
    paintedRef.current = null
    paintStyle(elementRef.current, positionStrategy.calcStyle(pos), tracked)
  })
  const colWidth = calcGridColWidth(props)
  const minConstraints = useMemo(
    () => [calcGridItemWHPx(minW, colWidth, margin[0]), calcGridItemWHPx(minH, rowHeight, margin[1])],
    [minW, minH, colWidth, rowHeight, margin])
  const maxConstraints = useMemo(
    () => [calcGridItemWHPx(maxW, colWidth, margin[0]), calcGridItemWHPx(maxH, rowHeight, margin[1])],
    [maxW, maxH, colWidth, rowHeight, margin])
  const resizableOpts = useMemo(() => ({ disabled: !isResizable }), [isResizable])

  const onResizeKeyDown = (e, axis) => {
    if (!isResizable || resizing || dragging || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return
    const [dw, dh] = resizeKeyDelta(e.key, axis)
    if (dw === 0 && dh === 0) return
    e.preventDefault()
    e.stopPropagation()
    const node = e.currentTarget
    const logicalHandle = props.direction === 'rtl' ? mirrorHandleAxis(axis) : axis
    const { w: newW, h: newH } = applySizeConstraints(constraints, layoutItem,
      clamp(w + dw, minW, maxW), clamp(h + dh, minH, maxH), logicalHandle, constraintContext(elementRef.current ?? node))
    if (newW === w && newH === h) return
    const data = { e: e.nativeEvent, node, handle: logicalHandle }
    props.onResizeStart?.(i, w, h, data)
    props.onResize?.(i, newW, newH, data)
    props.onResizeStop?.(i, newW, newH, data)
  }
  const renderDefaultHandle = (axis, ref) => {
    const verticalOnly = axis === 'n' || axis === 's'
    const maxVal = verticalOnly ? maxH : maxW
    return jsx('span', {
      ref,
      className: `react-resizable-handle react-resizable-handle-${axis}`,
      tabIndex: 0,
      role: 'slider',
      'aria-label': HANDLE_LABELS[axis],
      'aria-orientation': verticalOnly ? 'vertical' : axis === 'e' || axis === 'w' ? 'horizontal' : undefined,
      'aria-valuemin': verticalOnly ? minH : minW,
      'aria-valuemax': Number.isFinite(maxVal) ? maxVal : undefined,
      'aria-valuenow': verticalOnly ? h : w,
      'aria-valuetext': `${w} by ${h}`,
      onKeyDown: (e) => onResizeKeyDown(e, axis),
    })
  }

  const child = Children.only(children)
  const childProps = child.props
  return jsx(DraggableCore, {
    disabled: !isDraggable,
    onStart: onDragStart,
    onDrag,
    onStop: onDragStop,
    cancel: '.react-resizable-handle',
    scale: transformScale,
    nodeRef: elementRef,
    children: jsx(Resizable, {
      draggableOpts: resizableOpts,
      className: isResizable ? undefined : 'react-resizable-hide',
      width: pos.width,
      height: pos.height,
      minConstraints,
      maxConstraints,
      onResizeStart: resizeEvent(props.onResizeStart, () => setResizing(true)),
      onResize: resizeEvent(props.onResize, undefined, true),
      onResizeStop: resizeEvent(props.onResizeStop, () => {
        setResizing(false)
        resizePositionRef.current = ZERO_POSITION
      }),
      transformScale,
      resizeHandles: props.direction === 'rtl' && props.resizeHandles ? props.resizeHandles.map(mirrorHandleAxis) : props.resizeHandles ?? ['se'],
      handle: isResizable ? renderDefaultHandle : undefined,
      children: cloneElement(child, {
        ref: elementRef,
        className: cx('react-grid-item', childProps.className, className, isStatic && 'static', resizing && 'resizing',
          isDraggable && 'react-draggable', dragging && 'react-draggable-dragging', cssTransforms && 'cssTransforms'),
        style: { ...childProps.style, ...positionStrategy.calcStyle(pos) },
      }),
    }),
  })
}

const MEMO_KEYS = [
  'x', 'y', 'w', 'h', 'minW', 'maxW', 'minH', 'maxH', 'cols', 'rowHeight',
  'containerWidth', 'maxRows', 'margin', 'containerPadding', 'direction', 'children',
  'transformScale', 'isDraggable', 'isResizable', 'isBounded', 'cssTransforms',
  'onDrag', 'onDragStop', 'onResize', 'onResizeStop',
]
export const GridItem = memo(GridItemInner, (prev, next) => MEMO_KEYS.every((key) => prev[key] === next[key]))
