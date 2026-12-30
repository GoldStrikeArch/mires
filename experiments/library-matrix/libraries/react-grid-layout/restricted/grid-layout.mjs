// src/react/components/GridLayout.tsx without dropping, transfer and touch.
import { React, JsxRuntime } from '../../../node_modules/react-dom/matrix-entry.mjs'
import { boundLayoutInput, getCompactor } from '../../../node_modules/react-grid-layout/dist/chunk-UACNJJSA.mjs'
import {
  bottom, cloneLayoutItem, createHorizontalDragBase, getAllCollisions, moveWithoutMutation, resolveHorizontalDrag, withLayoutItem,
} from '../../../node_modules/react-grid-layout/dist/chunk-UV44HGRF.mjs'
import { GridItem, cx } from './grid-item.mjs'
import { childrenEqual, deepEqual, indexById, reboundLayout, sameCompactor, sameLayout, samePositions, synchronizeLayoutWithChildren } from './sync.mjs'

const { Children, isValidElement, useCallback, useEffect, useMemo, useRef, useState } = React
const { jsx, jsxs } = JsxRuntime

const defaultGridConfig = { cols: 12, rowHeight: 150, margin: [10, 10], containerPadding: null, maxRows: Infinity, direction: 'ltr' }
const defaultDragConfig = { enabled: true, bounded: false, threshold: 3 }
const defaultResizeConfig = { enabled: true, handles: ['se'] }

const isNorth = (handle) => handle.includes('n')
const isWest = (handle) => handle.includes('w')
const movedItem = (before, after, item) => after[before.indexOf(item)] ?? item
const samePlaceholder = (a, b) => a !== null && a.i === b.i && a.x === b.x && a.y === b.y && a.w === b.w && a.h === b.h
const useConfig = (defaults, partial) => useMemo(() => ({ ...defaults, ...partial }), [defaults, partial])
const useEvent = (fn) => {
  const ref = useRef(fn)
  ref.current = fn
  return useCallback((...args) => ref.current(...args), [])
}

// `authored` is the layout the application passed; `layout` is the same one within the grid's bounds.
const GridLayoutCore = (props) => {
  const {
    children, width, positionStrategy, constraints, authored, layout: propsLayout, autoSize, className, style, onLayoutChange,
    onDragStart: onDragStartProp, onDrag: onDragProp, onDragStop: onDragStopProp,
    onResizeStart: onResizeStartProp, onResize: onResizeProp, onResizeStop: onResizeStopProp,
  } = props
  const { cols, rowHeight, maxRows, margin, containerPadding, direction } = useConfig(defaultGridConfig, props.gridConfig)
  const drag = useConfig(defaultDragConfig, props.dragConfig)
  const resize = useConfig(defaultResizeConfig, props.resizeConfig)
  const compactor = props.compactor ?? getCompactor('vertical')
  const { allowOverlap, preventCollision = false } = compactor
  const useCSSTransforms = positionStrategy.type === 'transform'
  const transformScale = positionStrategy.scale
  const geometry = { cols, margin, maxRows, rowHeight, containerWidth: width, containerPadding: containerPadding ?? margin, direction }

  const [mounted, setMounted] = useState(false)
  const [layout, setLayout] = useState(() => synchronizeLayoutWithChildren(propsLayout, children, cols, compactor, maxRows))
  const [activeDrag, setActiveDrag] = useState(null)
  const [resizing, setResizing] = useState(false)
  const oldDragItemRef = useRef(null)
  const horizontalDragBaseRef = useRef(null)
  const oldResizeItemRef = useRef(null)
  const settledRef = useRef(null)
  const prevLayoutRef = useRef(layout)
  const prevRef = useRef({ authored, children, cols, maxRows, compactor })
  const layoutMap = useMemo(() => indexById(layout), [layout])
  const layoutRef = useRef(layout)
  layoutRef.current = layout
  const horizontalDragConfigRef = useRef(null)
  horizontalDragConfigRef.current = { compactor, cols, preventCollision }
  const prevHorizontalConfigRef = useRef({ compactor, cols, preventCollision })
  const activeDragRef = useRef(activeDrag)
  activeDragRef.current = activeDrag
  const layoutMapRef = useRef(layoutMap)
  layoutMapRef.current = layoutMap

  const move = useCallback(
    (from, item, x, y) => moveWithoutMutation(compactor.type, from, item, x, y, true, preventCollision, allowOverlap),
    [compactor.type, preventCollision, allowOverlap])
  useEffect(() => {
    settledRef.current = null
    const prev = prevHorizontalConfigRef.current
    if (cols !== prev.cols || preventCollision !== prev.preventCollision || !sameCompactor(compactor, prev.compactor)) {
      horizontalDragBaseRef.current = null
      prevHorizontalConfigRef.current = { compactor, cols, preventCollision }
    }
  }, [compactor, cols, preventCollision, move])
  useEffect(() => {
    setMounted(true)
    if (!deepEqual(layout, propsLayout)) onLayoutChange(layout)
  }, [])
  useEffect(() => {
    if (activeDrag) return
    const prev = prevRef.current
    const layoutChanged = !deepEqual(authored, prev.authored)
    const boundsChanged = cols !== prev.cols || maxRows !== prev.maxRows
    const childrenChanged = !childrenEqual(children, prev.children)
    if (layoutChanged || boundsChanged || childrenChanged || !sameCompactor(compactor, prev.compactor)) {
      const base = layoutChanged ? propsLayout : boundsChanged ? reboundLayout(layout, propsLayout, children, cols, maxRows) : layout
      const next = synchronizeLayoutWithChildren(base, children, cols, compactor, maxRows)
      if (!deepEqual(next, layout)) setLayout(next)
    }
    prevRef.current = { authored, children, cols, maxRows, compactor }
  }, [propsLayout, children, cols, maxRows, compactor, activeDrag, layout])
  const notifyLayoutChange = useCallback((next) => {
    if (sameLayout(next, prevLayoutRef.current)) return
    prevLayoutRef.current = next
    onLayoutChange(next)
  }, [onLayoutChange])
  useEffect(() => {
    if (activeDrag) return
    notifyLayoutChange(layout)
  }, [layout, activeDrag, notifyLayoutChange])
  const containerHeight = useMemo(() => {
    const rows = bottom(layout)
    return `${rows * rowHeight + (rows - 1) * margin[1] + geometry.containerPadding[1] * 2}px`
  }, [layout, rowHeight, margin, containerPadding])

  const commitGesture = (key, currentLayout, compacted, newLayout, moved, placeholder) => {
    if (samePositions(compacted, currentLayout)) {
      const unchanged = samePlaceholder(activeDragRef.current, placeholder)
      settledRef.current = { key, layout: unchanged ? currentLayout : compacted, newLayout, moved, placeholder }
      if (unchanged) return
    } else {
      settledRef.current = null
    }
    activeDragRef.current = placeholder
    layoutRef.current = compacted
    setLayout(compacted)
    setActiveDrag(placeholder)
  }
  const itemOf = (currentLayout, i) => (currentLayout === layout ? layoutMapRef.current.get(i) : currentLayout.find((it) => it.i === i))

  const onDragStart = useCallback((i, _x, _y, data) => {
    const l = layoutMapRef.current.get(i)
    if (!l) return
    const config = horizontalDragConfigRef.current
    const nextBase = config.compactor.type === 'horizontal'
      ? createHorizontalDragBase(layoutRef.current, l, config.compactor, config.cols, config.preventCollision) : null
    settledRef.current = null
    oldDragItemRef.current = cloneLayoutItem(l)
    horizontalDragBaseRef.current = nextBase
    const startPlaceholder = { w: l.w, h: l.h, x: l.x, y: l.y, i }
    activeDragRef.current = startPlaceholder
    setActiveDrag(startPlaceholder)
    onDragStartProp(layoutRef.current, l, l, null, data.e, data.node)
  }, [onDragStartProp])
  const resolveDragStep = (currentLayout, l, i, x, y) => {
    const base = horizontalDragBaseRef.current
    if (base && base.oldItem.i === i && base.cols === cols && base.owned.has(currentLayout) && sameCompactor(base.compactor, compactor) &&
      compactor.type === 'horizontal' && !preventCollision && !allowOverlap) {
      return resolveHorizontalDrag(base, x, y, compactor, cols)
    }
    const newLayout = move(currentLayout, l, x, y)
    const compacted = compactor.compact(newLayout, cols)
    return { newLayout, compacted, moved: movedItem(currentLayout, newLayout, l) }
  }
  const onDrag = useEvent((i, x, y, { e, node }) => {
    if (oldDragItemRef.current?.i !== i) return
    const currentLayout = layoutRef.current
    const l = itemOf(currentLayout, i)
    if (!l) return
    const oldItem = oldDragItemRef.current
    const key = `${i},${x},${y}`
    const hit = settledRef.current
    if (hit?.key === key && hit.layout === currentLayout) {
      onDragProp(hit.newLayout, oldItem, hit.moved, hit.placeholder, e, node)
      return
    }
    const { newLayout, compacted, moved } = resolveDragStep(currentLayout, l, i, x, y)
    const landed = compacted.find((item) => item.i === i) ?? l
    const placeholder = { w: landed.w, h: landed.h, x: landed.x, y: landed.y, i }
    onDragProp(newLayout, oldItem, moved, placeholder, e, node)
    commitGesture(key, currentLayout, compacted, newLayout, moved, placeholder)
  })
  const onDragStop = useEvent((i, x, y, data) => {
    if (oldDragItemRef.current?.i !== i) return
    const oldItem = oldDragItemRef.current
    const currentLayout = layoutRef.current
    const l = itemOf(currentLayout, i)
    if (!l) return
    const { compacted: finalLayout, moved } = resolveDragStep(currentLayout, l, i, x, y)
    onDragStopProp(finalLayout, oldItem, moved, null, data.e, data.node)
    settledRef.current = null
    oldDragItemRef.current = null
    horizontalDragBaseRef.current = null
    activeDragRef.current = null
    setActiveDrag(null)
    setLayout(finalLayout)
    notifyLayoutChange(finalLayout)
  })
  const onResizeStart = useCallback((i, _w, _h, data) => {
    if (data.e.type === 'keydown' && (oldDragItemRef.current !== null || oldResizeItemRef.current !== null)) return
    const l = layoutMapRef.current.get(i)
    if (!l) return
    settledRef.current = null
    oldResizeItemRef.current = cloneLayoutItem(l)
    setResizing(true)
    onResizeStartProp(layoutRef.current, l, l, null, data.e, data.node)
  }, [onResizeStartProp])
  const onResize = useEvent((i, w, h, { handle, e, node }) => {
    if (oldResizeItemRef.current?.i !== i) return
    const currentLayout = layoutRef.current
    const oldItem = oldResizeItemRef.current
    const key = `${i},${w},${h},${handle}`
    const hit = settledRef.current
    if (hit?.key === key && hit.layout === currentLayout) {
      onResizeProp(hit.newLayout, oldItem, hit.moved, hit.placeholder, e, node)
      return
    }
    const item = itemOf(currentLayout, i)
    if (!item) return
    let { x, y } = item
    let shouldMove = isWest(handle) || isNorth(handle)
    if (isWest(handle)) {
      x = item.x + (item.w - w)
      if (x < 0) [w, x] = [item.w, 0]
    }
    if (isNorth(handle)) {
      y = item.y + (item.h - h)
      if (y < 0) [h, y] = [item.h, 0]
    }
    if (preventCollision && !allowOverlap) {
      const target = { ...item, w, h, x, y }
      if (getAllCollisions(currentLayout, target).some((c) => c.i !== i)) {
        [x, y, w, h, shouldMove] = [item.x, item.y, item.w, item.h, false]
      }
    }
    const [resizedLayout, l] = withLayoutItem(currentLayout, i, (it) => Object.assign(it, { w, h }, isNorth(handle) && { y }))
    if (!l) return
    const finalLayout = shouldMove ? move(resizedLayout, l, x, y) : resizedLayout
    const moved = movedItem(resizedLayout, finalLayout, l)
    // Read now: compaction moves the items of its input.
    const { w: mw, h: mh, x: mx, y: my } = moved
    const placeholder = { w: mw, h: mh, x: mx, y: my, i, static: true }
    onResizeProp(finalLayout, oldItem, moved, placeholder, e, node)
    const compacted = compactor.compact(finalLayout, cols)
    const resized = compacted.find((it) => it.i === i)
    if (resized && isNorth(handle)) resized.y = my
    commitGesture(key, currentLayout, compacted, finalLayout, moved, placeholder)
  })
  const onResizeStop = useEvent((i, _w, _h, data) => {
    if (oldResizeItemRef.current?.i !== i) return
    const finalLayout = compactor.compact(layoutRef.current, cols)
    const l = (layoutRef.current === layout ? layoutMapRef.current.get(i) : finalLayout.find((it) => it.i === i)) ?? null
    onResizeStopProp(finalLayout, oldResizeItemRef.current, l, null, data.e, data.node)
    settledRef.current = null
    oldResizeItemRef.current = null
    activeDragRef.current = null
    setActiveDrag(null)
    setResizing(false)
    setLayout(finalLayout)
    notifyLayoutChange(finalLayout)
  })

  const processGridItem = (child) => {
    const l = child.key ? layoutMap.get(String(child.key)) : undefined
    if (!l) return null
    const draggable = l.isDraggable ?? (!l.static && drag.enabled)
    const resizable = l.isResizable ?? (!l.static && resize.enabled)
    return jsx(GridItem, {
      ...geometry,
      i: l.i, x: l.x, y: l.y, w: l.w, h: l.h, minW: l.minW, maxW: l.maxW, minH: l.minH, maxH: l.maxH, static: l.static,
      onDragStart, onDrag, onDragStop, onResizeStart, onResize, onResizeStop,
      isDraggable: draggable,
      isResizable: resizable,
      isBounded: draggable && drag.bounded && l.isBounded !== false,
      cssTransforms: useCSSTransforms && mounted,
      transformScale,
      positionStrategy,
      dragThreshold: drag.threshold,
      resizeHandles: l.resizeHandles ?? resize.handles,
      constraints,
      layoutItem: l,
      layout,
      children: child,
    }, l.i)
  }
  return jsxs('div', {
    dir: direction === 'rtl' ? 'rtl' : undefined,
    className: cx('react-grid-layout', className),
    style: { height: autoSize ? containerHeight : undefined, ...style },
    children: [
      Children.map(children, (child) => (isValidElement(child) ? processGridItem(child) : null)),
      activeDrag && jsx(GridItem, {
        ...geometry,
        i: activeDrag.i, x: activeDrag.x, y: activeDrag.y, w: activeDrag.w, h: activeDrag.h,
        className: cx('react-grid-placeholder', resizing && 'placeholder-resizing'),
        isDraggable: false,
        isResizable: false,
        isBounded: false,
        cssTransforms: useCSSTransforms,
        transformScale,
        positionStrategy,
        constraints,
        layout,
        children: jsx('div', {}),
      }),
    ],
  })
}

export const GridLayout = (props) => {
  const cols = props.gridConfig?.cols ?? defaultGridConfig.cols
  const maxRows = props.gridConfig?.maxRows ?? defaultGridConfig.maxRows
  const authored = props.layout
  const layout = useMemo(() => boundLayoutInput(authored, { cols, maxRows }, false), [authored, cols, maxRows])
  return jsx(GridLayoutCore, { ...props, authored, layout })
}
