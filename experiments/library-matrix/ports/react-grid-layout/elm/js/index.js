import { useCallback, useMemo, useState } from 'react'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'
import { GridLayout } from './grid-layout.js'
import { ask, connect } from './ports.js'

// The React and DOM half of the port. Layouts, the library's arithmetic and the user's choices are in
// src/*.elm.

const Tile = ({ tile, log }) => {
  log.tiles++
  return jsxs(Fragment, { children: [jsx('h3', { children: tile.title }), jsx('p', { children: tile.text })] })
}

const Dashboard = ({ setup, app }) => {
  const { log, config, style } = setup
  const [tiles, setTiles] = useState(setup.tiles)
  const [layout, setLayout] = useState(setup.layout)
  const [cols, setCols] = useState(setup.cols)
  const [width, setWidth] = useState(setup.width)
  const [compactor, setCompactor] = useState(setup.compactor)
  app.current = { layout, setTiles, setLayout, setCols, setWidth, setCompactor }
  const onLayoutChange = useCallback((next) => {
    log.changes++
    setLayout(next)
  }, [log])
  const children = useMemo(() => tiles.map((tile) => jsx('div', {
    className: 'tile', style: { backgroundColor: tile.color }, 'data-grid': tile.grid, children: jsx(Tile, { tile, log }),
  }, tile.id)), [tiles, log])
  return jsx(GridLayout, { className: 'dashboard', style, width, cols, compactor, layout, config, onLayoutChange, children })
}

// An update that takes the ones waiting from passive effects along.
const Pulse = ({ pulse }) => {
  pulse.current = useState(0)[1]
  return null
}

const styleOf = (element) => element.style.cssText

const mouse = (target, type, { left, top }) => flushSync(() => {
  target.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, button: 0, clientX: left, clientY: top }))
})

const createHost = ({ scroll }, scale) => {
  const host = document.createElement('div')
  host.style.cssText = `position: absolute; left: 0px; top: 0px; white-space: nowrap; overflow: ${scroll ? 'auto' : 'visible'}`
  if (scale !== 1) {
    host.style.transform = `scale(${scale})`
    host.style.transformOrigin = '0px 0px'
  }
  document.body.appendChild(host)
  return host
}

export function run(input) {
  connect()
  const { error, scale, usesTransforms, measuresContainer, ...state } = ask('start', { input })
  if (error) return [['error', error]]
  const log = { tiles: 0, changes: 0 }
  const setup = {
    ...state,
    log,
    config: { scale, usesTransforms, measuresContainer, autoSize: input.height === null, isRtl: input.rtl },
    style: input.height === null ? { position: 'relative' } : { position: 'relative', height: `${input.height}px` },
  }
  const app = { current: null }
  const pulse = { current: null }
  const host = createHost(input, scale)
  const root = createRoot(host)
  const settle = () => {
    for (let i = 0; i < 2; i++) flushSync(() => pulse.current((n) => n + 1))
  }

  try {
    flushSync(() => root.render(jsxs(Fragment, { children: [jsx(Dashboard, { setup, app }), jsx(Pulse, { pulse })] })))
    settle()
    const grid = host.firstElementChild

    const gesture = (tile, target) => {
      const { left, top, width, height } = target.getBoundingClientRect()
      let at = ask('press', { rect: { left, top, width, height } })
      mouse(target, 'mousedown', at)
      for (let tick = 0; tick < input.ticks; tick++) {
        at = ask('move')
        mouse(target, 'mousemove', at)
        ask('painted', { css: [styleOf(tile), styleOf(grid.lastElementChild)] })
      }
      mouse(target, 'mouseup', at)
    }
    const pressKey = (handle) => {
      const key = ask('pickKey')
      flushSync(() => handle.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key })))
    }
    const step = (op) => {
      const { tile: n, edit } = ask('step', { op, layout: app.current.layout, children: grid.childElementCount })
      if (edit) {
        if (edit.length === 0) return
        flushSync(() => {
          for (const { setter, value } of edit) app.current[setter](value)
        })
      } else if (n !== undefined) {
        const tile = grid.children[n]
        if (op === 'drag') gesture(tile, tile.firstElementChild)
        else {
          const handles = tile.querySelectorAll('.react-resizable-handle')
          if (handles.length === 0) return
          const handle = handles[ask('pickHandle', { count: handles.length })]
          if (op === 'resize') gesture(tile, handle)
          else pressKey(handle)
        }
      } else return
      settle()
    }

    const out = []
    const look = (op) => {
      const css = []
      for (let n = 0; n < grid.children.length; n += input.stride) css.push(styleOf(grid.children[n]))
      out.push(ask('look', {
        op, layout: app.current.layout, children: grid.childElementCount, height: grid.style.height, css, tiles: log.tiles, changes: log.changes,
      }))
      if (input.detail) out.push(host.innerHTML)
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
