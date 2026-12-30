// The dashboard and its user: random tiles, then drags, resizes and edits through DOM events.
import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'

const { useCallback, useMemo, useState } = React
const { Fragment, jsx, jsxs } = JsxRuntime
const { flushSync } = ReactDOM

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0
const hashString = (h, s) => {
  for (let i = 0; i < s.length; i++) h = mix(h, s.charCodeAt(i))
  return h
}
// Grid units are whole numbers or quarters. NaN or infinity must not erase the hash so far.
const mixUnits = (h, v) => mix(h, Number.isFinite(v) ? v * 4 : 0)
const hashItem = (h, item) => {
  if (!item) return mix(h, -1)
  return mixUnits(mixUnits(mixUnits(mixUnits(h, item.x), item.y), item.w), item.h)
}
const hashLayout = (h, layout) => {
  for (const item of layout) h = mix(hashItem(hashString(h, item.i), item), (item.static ? 2 : 0) + (item.moved ? 1 : 0))
  return h
}

const TITLES = ['Revenue', 'Größe', '売上', 'Traffic 📈', 'Обзор', 'Errors & <alerts>', 'Latency', 'Café']
const KEYS = ['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp']
const HANDLES = ['se', 'sw', 'ne', 'nw', 's', 'n', 'e', 'w']

export const createRun = (library) => {
  const { GridLayout, getCompactor, defaultConstraints, gridBounds, minMaxSize, containerBounds, snapToGrid, aspectRatio } = library

  const Tile = ({ tile, log }) => {
    log.tiles++
    return jsxs(Fragment, { children: [jsx('h3', { children: tile.title }), jsx('p', { children: tile.text })] })
  }

  const Dashboard = ({ setup, app }) => {
    const { log } = setup
    const [tiles, setTiles] = useState(setup.tiles)
    const [layout, setLayout] = useState(setup.layout)
    const [cols, setCols] = useState(setup.cols)
    const [width, setWidth] = useState(setup.width)
    const [compactor, setCompactor] = useState(setup.compactor)
    app.current = { tiles, layout, setTiles, setLayout, setCols, setWidth, setCompactor }
    const gridConfig = useMemo(() => ({ ...setup.grid, cols }), [setup, cols])
    const onLayoutChange = useCallback((next) => {
      log.changes++
      setLayout(next)
    }, [log])
    const children = useMemo(() => tiles.map((tile) => jsx('div', {
      className: 'tile', style: { backgroundColor: tile.color }, 'data-grid': tile.grid, children: jsx(Tile, { tile, log }),
    }, tile.id)), [tiles, log])
    return jsx(GridLayout, {
      className: 'dashboard', style: setup.style, width, autoSize: setup.autoSize, layout, gridConfig, compactor,
      dragConfig: setup.drag, resizeConfig: setup.resize, positionStrategy: setup.strategy, constraints: setup.constraints,
      onLayoutChange, ...setup.handlers, children,
    })
  }

  // React gives updates from passive effects a lower priority than flushSync renders. A flushed
  // update anywhere in the root takes them along.
  const Pulse = ({ pulse }) => {
    pulse.current = useState(0)[1]
    return null
  }

  // Counts how often an item is styled: once per item render and once per painted pointer move.
  const countingStrategy = (name, log) => {
    const base = name === 'absolute' ? library.absoluteStrategy
      : name === 'scaled' ? library.createScaledStrategy(0.5) : library.transformStrategy
    return { ...base, calcStyle: (position) => {
      log.styled++
      return base.calcStyle(position)
    } }
  }
  const makeCompactor = (name) => {
    if (name === 'default') return undefined
    const [type, mode] = name.split('-')
    return getCompactor(type === 'none' ? null : type, mode === 'overlap', mode === 'fixed')
  }
  const makeConstraints = ({ constraints: name, step }) => {
    if (name === 'snap') return [...defaultConstraints, snapToGrid(step, 1)]
    if (name === 'aspect') return [gridBounds, minMaxSize, aspectRatio(4 / 3)]
    if (name === 'container') return [containerBounds, minMaxSize]
    return defaultConstraints
  }

  return function run(input) {
    const random = mulberry32(input.seed)
    const int = (n) => Math.floor(random() * n)
    const content = mulberry32(input.seed + input.salt)
    const pick = (n) => Math.floor(content() * n)

    let constraints
    try {
      constraints = makeConstraints(input)
    } catch (error) {
      return [['error', error.message]]
    }

    // An authored item names every field, so that it has the same keys as the library's copies.
    const makeItem = (i, cols, rows) => {
      const w = Math.min(cols, 1 + pick(4))
      const item = {
        i, x: pick(cols - w + 1), y: pick(rows), w, h: 1 + pick(3), minW: undefined, maxW: undefined, minH: undefined, maxH: undefined,
        moved: false, static: pick(100) < input.statics, isDraggable: undefined, isResizable: undefined,
        resizeHandles: undefined, constraints: undefined, isBounded: undefined,
      }
      if (pick(100) < input.variety) {
        switch (pick(8)) {
          case 0: item.minW = 2; item.maxW = 5; break
          case 1: item.minH = 2; item.maxH = 4; break
          case 2: item.isDraggable = false; break
          case 3: item.isResizable = false; break
          case 4: item.resizeHandles = ['e', 'sw']; break
          case 5: item.constraints = [snapToGrid(2, 1)]; break
          case 6: item.isBounded = false; break
          case 7: item.static = true; item.isDraggable = true; break
        }
      }
      if (input.wild) {
        switch (pick(8)) {
          case 0: item.x = -3; break
          case 1: item.w = cols + 4; break
          case 2: item.y = Infinity; break
          case 3: item.h = 0; break
          case 4: item.x = NaN; item.w = -Infinity; break
          case 5: item.minW = 6; item.maxW = 3; break
          case 6: item.y = -2; item.maxH = 0; break
        }
      }
      if (input.fractions) {
        item.x += pick(4) / 4
        item.y += pick(4) / 4
        item.h += pick(4) / 4
      }
      return item
    }
    const makeTile = (n) => ({
      id: input.prefix + n,
      title: TITLES[pick(TITLES.length)] + ' ' + n,
      text: 'Value ' + pick(1000),
      color: `rgb(${pick(256)}, ${pick(256)}, ${pick(256)})`,
      grid: undefined,
    })
    // About as many rows as a full grid of these tiles has.
    const rowsFor = (count, cols) => 1 + Math.floor(count * 5 / cols)
    const makeLayout = (tiles, cols) => tiles.map((tile) => makeItem(tile.id, cols, rowsFor(tiles.length, cols)))

    let nextTile = 0
    let cols = input.columns[0]
    let mode = 0
    let hash = 0
    const tiles = Array.from({ length: input.tiles }, () => makeTile(nextTile++))
    const log = { tiles: 0, styled: 0, changes: 0, events: 0 }
    const listen = (kind) => (layout, before, after, placeholder) => {
      log.events++
      hash = hashItem(hashItem(hashItem(mix(mix(hash, kind), layout.length), before), after), placeholder)
    }
    const setup = {
      tiles, layout: makeLayout(tiles, cols), cols, width: input.width, compactor: makeCompactor(input.compactors[0]), constraints, log,
      autoSize: input.height === null,
      style: input.height === null ? { position: 'relative' } : { position: 'relative', height: input.height + 'px' },
      grid: { rowHeight: input.rowHeight, margin: input.margin, containerPadding: input.padding, direction: input.rtl ? 'rtl' : 'ltr' },
      drag: { bounded: input.bounded, enableUserSelectHack: false },
      resize: { handles: HANDLES.slice(0, input.handles), enableUserSelectHack: false },
      strategy: countingStrategy(input.strategy, log),
      handlers: { onDragStart: listen(1), onDrag: listen(2), onDragStop: listen(3), onResizeStart: listen(4), onResize: listen(5), onResizeStop: listen(6) },
    }

    const app = { current: null }
    const pulse = { current: null }
    const host = document.createElement('div')
    host.style.cssText = 'position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: ' + (input.scroll ? 'auto' : 'visible')
    if (input.strategy === 'scaled') {
      host.style.transform = 'scale(0.5)'
      host.style.transformOrigin = '0px 0px'
    }
    document.body.appendChild(host)
    const root = ReactDOMClient.createRoot(host)
    const settle = () => {
      for (let i = 0; i < 2; i++) flushSync(() => pulse.current((n) => n + 1))
    }
    const mouse = (target, type, x, y) => flushSync(() => {
      target.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, clientX: x, clientY: y }))
    })

    try {
      flushSync(() => root.render(jsxs(Fragment, { children: [jsx(Dashboard, { setup, app }), jsx(Pulse, { pulse })] })))
      settle()
      const grid = host.firstElementChild
      const styleOf = (element) => element.style.cssText

      // Presses at a point of `target`, moves the pointer in one general direction and releases it.
      const gesture = (tile, target, across, down) => {
        const rect = target.getBoundingClientRect()
        let x = Math.round(rect.left + rect.width * across)
        let y = Math.round(rect.top + rect.height * down)
        const vx = int(2 * input.reach + 1) - input.reach
        const vy = int(2 * input.reach + 1) - input.reach
        mouse(target, 'mousedown', x, y)
        for (let tick = 0; tick < input.ticks; tick++) {
          x += vx + int(9) - 4
          y += vy + int(9) - 4
          mouse(target, 'mousemove', x, y)
          hash = hashString(hashString(hash, styleOf(tile)), styleOf(grid.lastElementChild))
        }
        mouse(target, 'mouseup', x, y)
      }
      const randomTile = () => grid.children[int(grid.childElementCount)]
      const randomHandle = (tile) => {
        const handles = tile.querySelectorAll('.react-resizable-handle')
        return handles.length === 0 ? null : handles[int(handles.length)]
      }

      const out = []
      const look = (op) => {
        const { tiles, layout } = app.current
        hash = hashLayout(hash, layout)
        const { children } = grid
        for (let n = 0; n < children.length; n += input.stride) hash = hashString(hash, styleOf(children[n]))
        out.push([op, tiles.length, layout.length, children.length, grid.style.height, log.tiles, log.styled, log.changes, log.events, hash])
        if (input.detail) out.push(host.innerHTML)
      }
      const edit = (change) => {
        flushSync(change)
        settle()
      }
      const step = (op) => {
        const { tiles, layout, setTiles, setLayout, setCols, setWidth, setCompactor } = app.current
        switch (op) {
          case 'drag': {
            if (tiles.length === 0) return
            const tile = randomTile()
            gesture(tile, tile.firstElementChild, random(), random())
            return settle()
          }
          case 'resize': {
            if (tiles.length === 0) return
            const tile = randomTile()
            const handle = randomHandle(tile)
            if (handle === null) return
            gesture(tile, handle, 0.5, 0.5)
            return settle()
          }
          case 'key': {
            if (tiles.length === 0) return
            const handle = randomHandle(randomTile())
            if (handle === null) return
            const key = KEYS[int(KEYS.length)]
            return edit(() => handle.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key })))
          }
          case 'add': {
            const tile = makeTile(nextTile++)
            const kind = int(3)
            if (kind === 1) {
              const { x, y, w, h } = makeItem(tile.id, cols, rowsFor(tiles.length, cols))
              tile.grid = { x, y, w, h, minW: 1, maxW: 6, minH: undefined, maxH: 4 }
            }
            return edit(() => {
              setTiles((current) => [...current, tile])
              if (kind === 2) setLayout((current) => [...current, { ...makeItem(tile.id, cols, 1), x: 0, y: Infinity }])
            })
          }
          case 'remove': {
            if (tiles.length === 0) return
            const { id } = tiles[int(tiles.length)]
            return edit(() => setTiles((current) => current.filter((tile) => tile.id !== id)))
          }
          case 'rename': {
            if (tiles.length === 0) return
            const { id } = tiles[int(tiles.length)]
            const text = 'Value ' + pick(1000)
            return edit(() => setTiles((current) => current.map((tile) => (tile.id === id ? { ...tile, text } : tile))))
          }
          case 'static': {
            if (layout.length === 0) return
            const { i } = layout[int(layout.length)]
            return edit(() => setLayout((current) => current.map((item) => (item.i === i ? { ...item, static: !item.static } : item))))
          }
          case 'load':
            return edit(() => setLayout(makeLayout(tiles, cols)))
          case 'cols':
            cols = input.columns[int(input.columns.length)]
            return edit(() => setCols(cols))
          case 'width': {
            const width = input.width - 40 * int(6)
            return edit(() => setWidth(width))
          }
          case 'compactor': {
            mode = (mode + 1) % input.compactors.length
            const compactor = makeCompactor(input.compactors[mode])
            return edit(() => setCompactor(compactor))
          }
        }
      }

      look('mount')
      for (let n = 0; n < input.steps; n++) {
        const op = input.script[n % input.script.length]
        step(op)
        look(op)
      }
      return out
    } finally {
      flushSync(() => root.unmount())
      host.remove()
    }
  }
}
