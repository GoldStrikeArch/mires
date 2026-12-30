import { Children, cloneElement, memo, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { jsx } from 'react/jsx-runtime'
import { DraggableCore } from './draggable-core.js'
import { createEdgeScroll } from './edge-scroll.js'
import { ask } from './ports.js'
import { Resizable } from './resizable.js'

export const classes = (...names) => names.filter(Boolean).join(' ')

const point = ({ left, top }) => ({ left, top })
const cornerOf = (element) => point(element.getBoundingClientRect())

const paintStyle = (element, style, tracked) => {
  for (const name of tracked) if (style[name] == null) element.style[name] = ''
  for (const [name, value] of Object.entries(style)) {
    tracked.add(name)
    element.style[name] = value
  }
}

// `item` has the props that Elm gives a tile. `config` does not change while the grid is mounted.
const GridItemInner = ({ item, children, className, usesTransforms, cols, width, config, onEffects }) => {
  const { isDraggable, isResizable, isStatic, handles: axes, minW, minH, maxW, maxH } = item
  const [isDragging, setDragging] = useState(false)
  const [isResizing, setResizing] = useState(false)
  const elementRef = useRef(null)
  const paintedRef = useRef(null)
  const edgeScrollRef = useRef(null)
  const stopEdgeScroll = () => {
    edgeScrollRef.current?.stop()
    edgeScrollRef.current = null
  }
  useEffect(() => stopEdgeScroll, [])

  const { style, rect, handles } = ask('item', { item, isDragging, isResizing })
  const paint = (live) => paintStyle(elementRef.current, live, (paintedRef.current ??= new Set()))
  // Only a constraint can ask for the height.
  const containerHeight = (node) => (config.measuresContainer ? node.offsetParent?.clientHeight ?? 0 : 0)

  const onDragStart = (event, node, at) => {
    const { offsetParent: parent } = node
    if (!parent) return
    const { effects } = ask('startDrag', {
      item,
      client: { left: event.clientX, top: event.clientY },
      point: at,
      node: cornerOf(node),
      parent: cornerOf(parent),
      scroll: { left: parent.scrollLeft, top: parent.scrollTop },
      border: { left: parent.clientLeft, top: parent.clientTop },
    })
    stopEdgeScroll()
    edgeScrollRef.current = createEdgeScroll(node)
    setDragging(true)
    onEffects(effects)
  }
  const onDrag = (event, node, at) => {
    if (!isDragging) return
    const { effects, paint: live } = ask('drag', {
      item, client: { left: event.clientX, top: event.clientY }, point: at, parentHeight: node.offsetParent.clientHeight,
    })
    if (live === null) return
    edgeScrollRef.current?.feed(event.clientX, event.clientY)
    paint(live)
    onEffects(effects)
  }
  const onDragStop = () => {
    stopEdgeScroll()
    if (!isDragging) return
    const { effects } = ask('stopDrag', { item })
    setDragging(false)
    onEffects(effects)
  }

  const min = useMemo(() => ask('pixelSize', { w: minW ?? 1, h: minH ?? 1 }), [minW, minH, cols, width])
  const max = useMemo(() => ask('pixelSize', { w: maxW ?? Infinity, h: maxH ?? Infinity }), [maxW, maxH, cols, width])
  const draggableOpts = useMemo(() => ({ disabled: !isResizable }), [isResizable])
  // Only the axes that move the origin use the handle position in the size delta.
  const gripOf = (node, at, axis) => {
    const { measureOrigin } = handles.find((handle) => handle.axis === axis)
    return { point: at, node: measureOrigin ? cornerOf(node) : at, limits: { min, max } }
  }
  const constrainResize = (node, handle, isStart) => {
    onEffects(ask('constrainResize', { item, handle, isStart, containerHeight: containerHeight(node) }).effects)
  }
  const onResizeStart = (node, handle, at) => {
    ask('startResize', { item, handle, size: { width: rect.width, height: rect.height }, ...gripOf(node, at, handle) })
    setResizing(true)
    constrainResize(node, handle, true)
  }
  const onResize = (node, handle, at) => {
    const { paint: live } = ask('resize', { item, handle, ...gripOf(node, at, handle) })
    if (live === null) return
    paint(live)
    constrainResize(node, handle, false)
  }
  const onResizeStop = (node, handle, at) => {
    setResizing(false)
    onEffects(ask('stopResize', { item, handle, containerHeight: containerHeight(node), ...gripOf(node, at, handle) }).effects)
  }
  const onKeyDown = (event, handle) => {
    if (isResizing || isDragging || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return
    const answer = ask('key', { item, handle, key: event.key, containerHeight: containerHeight(elementRef.current) })
    if (answer === null) return
    event.preventDefault()
    event.stopPropagation()
    onEffects(answer.effects)
  }

  useLayoutEffect(() => {
    if (isDragging && !edgeScrollRef.current) edgeScrollRef.current = createEdgeScroll(elementRef.current)
  }, [isDragging])
  // React knows nothing of what the pointer moves painted.
  useLayoutEffect(() => {
    const tracked = paintedRef.current
    if (!tracked) return
    paintedRef.current = null
    paintStyle(elementRef.current, ask('style', { rect }), tracked)
  })

  const renderHandle = (axis, ref) => {
    const handleClass = `react-resizable-handle react-resizable-handle-${axis}`
    if (!isResizable) return jsx('span', { className: handleClass, ref })
    const { axis: _, measureOrigin, ...aria } = handles.find((handle) => handle.axis === axis)
    return jsx('span', { ref, className: handleClass, tabIndex: 0, role: 'slider', ...aria, onKeyDown: (event) => onKeyDown(event, axis) })
  }

  const child = Children.only(children)
  return jsx(DraggableCore, {
    disabled: !isDraggable,
    onStart: onDragStart,
    onDrag,
    onStop: onDragStop,
    cancel: '.react-resizable-handle',
    scale: config.scale,
    nodeRef: elementRef,
    children: jsx(Resizable, {
      draggableOpts,
      className: isResizable ? undefined : 'react-resizable-hide',
      axes,
      renderHandle,
      onResizeStart,
      onResize,
      onResizeStop,
      children: cloneElement(child, {
        ref: elementRef,
        className: classes('react-grid-item', child.props.className, className, isStatic && 'static', isResizing && 'resizing',
          isDraggable && 'react-draggable', isDragging && 'react-draggable-dragging', usesTransforms && 'cssTransforms'),
        style: { ...child.props.style, ...style },
      }),
    }),
  })
}

const ITEM_KEYS = ['x', 'y', 'w', 'h', 'minW', 'maxW', 'minH', 'maxH', 'isDraggable', 'isResizable', 'isBounded']
const PROP_KEYS = ['children', 'usesTransforms', 'cols', 'width', 'config', 'onEffects']

export const GridItem = memo(GridItemInner, (prev, next) =>
  ITEM_KEYS.every((key) => prev.item[key] === next.item[key]) && PROP_KEYS.every((key) => prev[key] === next[key]))
