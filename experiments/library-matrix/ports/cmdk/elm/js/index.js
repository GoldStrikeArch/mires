import { useState } from 'react'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'
import { Palette } from './palette.js'
import { ask, connect } from './ports.js'

// The React and DOM half of the port. The menu's state, the scores, the order, the commands and the
// user's choices are in src/*.elm.

// An update that takes the ones waiting from passive effects along.
const Pulse = ({ pulse }) => {
  pulse.current = useState(0)[1]
  return null
}

const createHost = () => {
  const host = document.createElement('div')
  host.style.cssText = 'position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif'
  document.body.appendChild(host)
  return host
}

export function run(input) {
  connect()
  const catalog = ask('start', { input })
  const log = { rendered: 0, changes: 0 }
  const app = { current: null }
  const pulse = { current: null }
  const host = createHost()
  const root = createRoot(host)
  const settle = () => {
    for (let i = 0; i < 2; i++) flushSync(() => pulse.current((n) => n + 1))
  }

  try {
    flushSync(() => root.render(jsxs(Fragment, {
      children: [jsx(Palette, { setup: { input, catalog, log }, app }), jsx(Pulse, { pulse })],
    })))
    settle()
    const box = host.querySelector('[cmdk-input]')
    const list = host.querySelector('[cmdk-list]')
    const findItems = () => list.querySelectorAll('[cmdk-item]')

    const point = (place, event) => findItems()[place].dispatchEvent(event)
    const actions = {
      edit: ({ start, text }) => {
        box.setRangeText(text, start, box.value.length, 'end')
        box.dispatchEvent(new Event('input', { bubbles: true }))
      },
      press: ({ init }) => box.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init })),
      hover: ({ place }) => point(place, new PointerEvent('pointermove', { bubbles: true })),
      click: ({ place }) => point(place, new MouseEvent('click', { bubbles: true, cancelable: true })),
      catalog: (action) => app.current.setCatalog(action.catalog),
      filtering: ({ filtering }) => app.current.setFiltering(filtering),
    }

    const out = []
    let items = 0
    const step = (op) => {
      const action = ask('act', { op, typed: box.value, items })
      if (action.type === 'nothing') return
      flushSync(() => actions[action.type](action))
      settle()
    }
    const look = (op) => {
      const shown = findItems()
      items = shown.length
      const values = []
      for (let n = 0; n < items; n += input.stride) values.push(shown[n].getAttribute('data-value'))
      const groups = Array.from(list.querySelectorAll('[cmdk-group]'), (group) => ({ value: group.getAttribute('data-value'), hidden: group.hidden }))
      const selected = list.querySelector('[cmdk-item][aria-selected="true"]')
      out.push(ask('look', {
        op,
        typed: box.value,
        items,
        values,
        groups,
        footer: host.querySelector('footer').textContent,
        selected: selected && selected.getAttribute('data-value'),
        isActive: selected !== null && box.getAttribute('aria-activedescendant') === selected.id,
        isEmpty: list.querySelector('[cmdk-empty]') !== null,
        scrollTop: list.scrollTop,
        ...log,
      }))
      if (input.detail) out.push(ask('normaliseIds', { html: host.innerHTML }))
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
