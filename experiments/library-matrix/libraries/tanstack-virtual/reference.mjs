// A virtualised list on @tanstack/react-virtual, after the "variable" example of its documentation,
// and a seeded user: jumps, wheel scrolling, resized rows, scroll-to-index, a growing list and a
// full re-measure. Scrolling goes through the element's real `scrollTop` and `scroll` events.
import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'
import { useVirtualizer } from '../../node_modules/@tanstack/react-virtual/matrix-entry.mjs'

const { useRef, useState } = React
const { jsx, jsxs } = JsxRuntime

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0

const ALIGN = ['start', 'center', 'end', 'auto']
const keepScroll = () => false

const List = ({ sizes, initialCount, chunk, height, overscan, handle }) => {
  const parentRef = useRef(null)
  const [count, setCount] = useState(initialCount)
  const virtualizer = useVirtualizer({
    count,
    getScrollElement: () => parentRef.current,
    estimateSize: (index) => sizes[index],
    overscan,
  })
  virtualizer.shouldAdjustScrollPositionOnItemSizeChange = keepScroll
  handle.current = virtualizer
  return jsxs('div', { className: 'app', children: [
    jsx('button', { type: 'button', onClick: () => setCount((value) => value + chunk), children: 'Load more' }),
    jsx('div', { ref: parentRef, className: 'list', style: { height: `${height}px`, width: '400px', overflow: 'auto' }, children:
      jsx('div', { style: { height: `${virtualizer.getTotalSize()}px`, width: '100%', position: 'relative' }, children:
        virtualizer.getVirtualItems().map((item) => jsx('div', {
          className: item.index % 2 ? 'odd' : 'even',
          style: { position: 'absolute', top: 0, left: 0, width: '100%', height: `${item.size}px`, transform: `translateY(${item.start}px)` },
          children: `Row ${item.index}`,
        }, item.index)) }) }),
  ] })
}

export function run(input) {
  const { count, chunk, grows, height, overscan, steps } = input
  const random = mulberry32(input.seed)
  const int = (n) => Math.floor(random() * n)
  const content = mulberry32(input.seed + input.salt)
  const sizes = Array.from({ length: count + chunk * grows }, () => 24 + Math.floor(content() * 57))
  const handle = { current: null }
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = ReactDOMClient.createRoot(host)
  const out = []
  try {
    ReactDOM.flushSync(() => root.render(jsx(List, { sizes, initialCount: count, chunk, height, overscan, handle })))
    const button = host.querySelector('button')
    const list = host.querySelector('.list')
    const virtualizer = handle.current
    let hash = 0
    let rendered = 0
    let rows = count
    const look = () => {
      const items = virtualizer.getVirtualItems()
      rendered += items.length
      for (const item of items) hash = mix(mix(mix(hash, item.index), item.start), item.size)
    }
    const scrollTo = (top) => {
      list.scrollTop = top
      list.dispatchEvent(new Event('scroll'))
      look()
    }
    look()
    if (input.detail) out.push(host.innerHTML)
    for (let step = 0; step < steps; step++) {
      const op = int(100)
      if (op < 35) {
        scrollTo(8 + int(virtualizer.getTotalSize() - height - 8))
      } else if (op < 65) {
        const direction = int(2) === 0 ? 1 : -1
        for (let tick = 4 + int(8); tick > 0; tick--) scrollTo(list.scrollTop + direction * (8 + int(120)))
      } else if (op < 85) {
        const items = virtualizer.getVirtualItems()
        const changes = 1 + int(6)
        ReactDOM.flushSync(() => {
          for (let i = 0; i < changes; i++) virtualizer.resizeItem(items[int(items.length)].index, 24 + int(120))
        })
        look()
      } else if (op < 95) {
        const [offset, align] = virtualizer.getOffsetForIndex(int(rows), ALIGN[int(4)])
        hash = mix(hash, align.length)
        scrollTo(Math.floor(offset))
      } else if (op < 98) {
        if (rows < sizes.length) {
          rows += chunk
          ReactDOM.flushSync(() => button.click())
          look()
        }
      } else {
        ReactDOM.flushSync(() => virtualizer.measure())
        look()
      }
      if (input.detail || step % 50 === 49) {
        const items = virtualizer.getVirtualItems()
        out.push([op, rows, items[0].index, items.at(-1).index, virtualizer.getTotalSize(), virtualizer.scrollOffset, list.scrollTop, hash])
      }
      if (input.detail) out.push(host.innerHTML)
    }
    out.push([rendered, hash])
    return out
  } finally {
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
  }
}
