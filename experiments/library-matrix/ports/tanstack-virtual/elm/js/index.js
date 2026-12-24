import Elm from 'elm-program'
import { useLayoutEffect, useReducer, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'

// The React and DOM half of the port, after libraries/tanstack-virtual/reference.mjs: the hook, the
// List component, the observers of the scroll element, and the driver's steps. The virtualizer's
// state and all of its arithmetic, and the user's choices, live in src/*.elm.

let port
let answer

// Elm answers inside the send (see languages/elm/build.mjs).
function ask(message) {
  answer = undefined
  port.send(message)
  if (answer === undefined) throw new Error('the Elm worker did not respond synchronously')
  return answer
}

function connect() {
  const { request, reply } = Elm.Main.init().ports
  port = request
  reply.subscribe((value) => { answer = value })
}

const RESET_DELAY = 150

const observeElementRect = (element, onRect) => {
  const read = () => onRect(Math.round(element.clientWidth), Math.round(element.clientHeight))
  read()
  const observer = new ResizeObserver(read)
  observer.observe(element, { box: 'content-box' })
  return () => observer.unobserve(element)
}

const observeElementOffset = (element, targetWindow, onOffset) => {
  let timer
  const reset = () => onOffset(element.scrollTop, false)
  const handler = () => {
    const offset = element.scrollTop
    targetWindow.clearTimeout(timer)
    timer = targetWindow.setTimeout(reset, RESET_DELAY)
    onOffset(offset, true)
  }
  element.addEventListener('scroll', handler, { passive: true })
  return () => {
    element.removeEventListener('scroll', handler)
    targetWindow.clearTimeout(timer)
  }
}

const scrollRange = (element) => element.scrollHeight - element.clientHeight

// The part of the Virtualizer that touches the page. Elm's answer to a change of state is null, or
// the `sync` argument of the `onChange` it asks for.
class Virtualizer {
  scrollElement = null
  targetWindow = null
  detachedFrom = null
  isTouching = false
  unsubs = []

  constructor(options) {
    this.options = options
    ask({ type: 'make', count: options.count })
  }

  render(options) {
    this.options = options
    return ask({ type: 'render', count: options.count })
  }

  notify(sync) {
    if (sync !== null) this.options.onChange(this, sync)
  }

  cleanup = () => {
    for (const unsubscribe of this.unsubs) unsubscribe()
    this.unsubs = []
    ask({ type: 'cleanup' })
    if (this.scrollElement) this.detachedFrom = this.scrollElement
    this.scrollElement = null
    this.targetWindow = null
  }

  observeTouch(element) {
    const options = { capture: true, passive: true }
    const onTouchStart = () => { this.isTouching = true }
    const onTouchEnd = () => { this.isTouching = false }
    element.addEventListener('touchstart', onTouchStart, options)
    element.addEventListener('touchend', onTouchEnd, options)
    element.addEventListener('touchcancel', onTouchEnd, options)
    return () => {
      element.removeEventListener('touchstart', onTouchStart, options)
      element.removeEventListener('touchend', onTouchEnd, options)
      element.removeEventListener('touchcancel', onTouchEnd, options)
      this.isTouching = false
    }
  }

  attach(element) {
    this.scrollElement = element
    this.targetWindow = element.ownerDocument.defaultView
    ask({ type: 'attach', again: element === this.detachedFrom, scrollTop: element.scrollTop })
    this.detachedFrom = null
    this.unsubs.push(observeElementRect(element, (width, height) => {
      this.notify(ask({ type: 'observeRect', width, height }))
    }))
    this.unsubs.push(observeElementOffset(element, this.targetWindow, (scrollTop, isScrolling) => {
      const elementMax = isScrolling ? scrollRange(element) : null
      this.notify(ask({ type: 'scroll', scrollTop, elementMax, isScrolling }))
    }))
    this.unsubs.push(this.observeTouch(element))
    element.scrollTo({ top: ask({ type: 'writeOffset' }), behavior: undefined })
    this.notify(ask({ type: 'attached', scrollTop: element.scrollTop, elementMax: scrollRange(element) }))
  }

  willUpdate() {
    const element = this.options.getScrollElement()
    if (this.scrollElement !== element) {
      this.cleanup()
      if (!element) return
      this.attach(element)
    }
    if (element && ask({ type: 'willUpdate' })) {
      this.notify(ask({ type: 'resetOffset', elementMax: scrollRange(element) }))
    }
  }

  resizeItem(index, size) {
    this.notify(ask({ type: 'resizeItem', index, size }))
  }

  measure() {
    this.notify(ask({ type: 'measure' }))
  }
}

const applyDirectStyles = (direct) => {
  if (direct.enabled) throw new Error('direct DOM updates are outside this port')
}

const useVirtualizer = ({ useFlushSync = true, directDomUpdates = false, ...options }) => {
  const rerender = useRef(useReducer((renders) => renders + 1, 0)[1]).current
  const direct = useRef({ enabled: directDomUpdates })
  direct.current.enabled = directDomUpdates
  const measuringFromRef = useRef(false)
  const resolved = {
    ...options,
    onChange: (instance, sync) => {
      applyDirectStyles(direct.current)
      if (useFlushSync && sync && !measuringFromRef.current) flushSync(rerender)
      else rerender()
      options.onChange?.(instance, sync)
    },
  }
  const [instance] = useState(() => new Virtualizer(resolved))
  const rendered = instance.render(resolved)
  useLayoutEffect(() => instance.cleanup, [])
  useLayoutEffect(() => {
    applyDirectStyles(direct.current)
    instance.willUpdate()
  })
  useLayoutEffect(() => {
    applyDirectStyles(direct.current)
  })
  return [instance, rendered]
}

const row = ({ index, start, size }) => jsx('div', {
  className: index % 2 ? 'odd' : 'even',
  style: { position: 'absolute', top: 0, left: 0, width: '100%', height: `${size}px`, transform: `translateY(${start}px)` },
  children: `Row ${index}`,
}, index)

const List = ({ initialCount, chunk, height, handle }) => {
  const parentRef = useRef(null)
  const [count, setCount] = useState(() => initialCount)
  const [virtualizer, { totalSize, items }] = useVirtualizer({ count, getScrollElement: () => parentRef.current })
  handle.current = virtualizer
  return jsxs('div', { className: 'app', children: [
    jsx('button', { type: 'button', onClick: () => setCount((value) => value + chunk), children: 'Load more' }),
    jsx('div', {
      ref: parentRef,
      className: 'list',
      style: { height: `${height}px`, width: '400px', overflow: 'auto' },
      children: jsx('div', {
        style: { height: `${totalSize}px`, width: '100%', position: 'relative' },
        children: items.map(row),
      }),
    }),
  ] })
}

export function run(input) {
  connect()
  const { seed, salt, count, chunk, grows, height, overscan, steps, detail } = input
  ask({ type: 'start', seed, salt, count, chunk, grows, height, overscan })
  const handle = { current: null }
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  const out = []
  try {
    flushSync(() => root.render(jsx(List, { initialCount: count, chunk, height, handle })))
    const button = host.querySelector('button')
    const list = host.querySelector('.list')
    const virtualizer = handle.current
    const look = () => ask({ type: 'look' })
    const scrollTo = (top) => {
      list.scrollTop = top
      list.dispatchEvent(new Event('scroll'))
      look()
    }
    const carryOut = (choice) => {
      switch (choice.do) {
        case 'scroll':
          return scrollTo(choice.top)
        case 'readScrollRange':
          return carryOut(ask({ type: 'scrollRange', elementMax: scrollRange(list) }))
        case 'ticks':
          for (const delta of choice.deltas) scrollTo(list.scrollTop + delta)
          return
        case 'resize':
          flushSync(() => {
            for (const { index, size } of choice.changes) virtualizer.resizeItem(index, size)
          })
          return look()
        case 'grow':
          flushSync(() => button.click())
          return look()
        case 'measure':
          flushSync(() => virtualizer.measure())
          return look()
      }
    }
    look()
    if (detail) out.push(host.innerHTML)
    for (let step = 0; step < steps; step++) {
      carryOut(ask({ type: 'choose' }))
      if (detail || step % 50 === 49) {
        const { op, rows, first, last, totalSize, offset, hash } = ask({ type: 'report' })
        out.push([op, rows, first, last, totalSize, offset, list.scrollTop, hash])
      }
      if (detail) out.push(host.innerHTML)
    }
    out.push(ask({ type: 'done' }))
    return out
  } finally {
    flushSync(() => root.unmount())
    host.remove()
  }
}
