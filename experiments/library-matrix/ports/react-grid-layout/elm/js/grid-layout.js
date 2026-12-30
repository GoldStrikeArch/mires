import { Children, isValidElement, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'
import { classes, GridItem } from './grid-item.js'
import { ask } from './ports.js'

// Layouts are numbers here; Elm has the items.

const childrenOf = (children) => {
  const found = []
  Children.forEach(children, (child) => {
    if (isValidElement(child) && child.key !== null) found.push({ key: child.key, grid: child.props['data-grid'] ?? null })
  })
  return found
}
const keysOf = (children) => Children.toArray(children).map((child) => child.key)

const GridLayoutCore = ({ children, cols, width, compactor, authored, layout: propsLayout, config, className, style, onLayoutChange }) => {
  const props = { cols, width, compactor }
  const [isMounted, setMounted] = useState(false)
  const [layout, setLayout] = useState(() => ask('create', { props, authored, layout: propsLayout, children: childrenOf(children) }))
  const [activeDrag, setActiveDrag] = useState(null)
  const [isResizing, setResizing] = useState(false)
  const previousChildrenRef = useRef(children)
  const items = new Map(ask('view', { props, layout }).map((item) => [item.i, item]))

  useEffect(() => {
    ask('configure', { props })
  }, [compactor, cols])
  useEffect(() => {
    setMounted(true)
    if (!ask('isAuthored', { layout, propsLayout })) onLayoutChange(layout)
  }, [])
  useEffect(() => {
    if (activeDrag) return
    const next = ask('synchronize', {
      props, authored, propsLayout, layout, children: childrenOf(children), keys: keysOf(children), previousKeys: keysOf(previousChildrenRef.current),
    })
    if (next !== null) setLayout(next)
    previousChildrenRef.current = children
  }, [propsLayout, children, cols, compactor, activeDrag, layout])
  useEffect(() => {
    if (activeDrag) return
    if (ask('notify', { layout })) onLayoutChange(layout)
  }, [layout, activeDrag, onLayoutChange])
  const containerHeight = useMemo(() => ask('containerHeight', { layout }), [layout])

  const setters = { setLayout, setActiveDrag, setResizing, onLayoutChange }
  const settersRef = useRef(setters)
  settersRef.current = setters
  const onEffects = useCallback((effects) => {
    for (const { type, value } of effects) settersRef.current[type](value)
  }, [])

  const shared = { cols, width, config, onEffects }
  return jsxs('div', {
    dir: config.isRtl ? 'rtl' : undefined,
    className: classes('react-grid-layout', className),
    style: { height: config.autoSize ? containerHeight : undefined, ...style },
    children: [
      Children.map(children, (child) => {
        const item = isValidElement(child) ? items.get(child.key) : undefined
        if (!item) return null
        return jsx(GridItem, { ...shared, item, usesTransforms: config.usesTransforms && isMounted, children: child }, item.i)
      }),
      activeDrag && jsx(GridItem, {
        ...shared,
        item: activeDrag,
        className: classes('react-grid-placeholder', isResizing && 'placeholder-resizing'),
        usesTransforms: config.usesTransforms,
        children: jsx('div', {}),
      }),
    ],
  })
}

export const GridLayout = ({ layout: authored, ...props }) => {
  const { cols } = props
  const layout = useMemo(() => ask('bound', { cols, layout: authored }), [authored, cols])
  return jsx(GridLayoutCore, { ...props, authored, layout })
}
