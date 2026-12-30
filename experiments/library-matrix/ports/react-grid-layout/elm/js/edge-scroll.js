import { ask } from './ports.js'

// react/components/edgeScroll.ts: scrolls the containers of a dragged node while the pointer is near
// their edges. Elm says how far.
const scrolls = (overflow) => overflow === 'auto' || overflow === 'scroll'

const scrollCandidates = (node) => {
  const x = []
  const y = []
  for (let element = node; element; element = element.parentElement) {
    const { overflowX, overflowY, direction } = window.getComputedStyle(element)
    if (scrolls(overflowX)) x.push({ element, isRtl: direction === 'rtl' })
    if (scrolls(overflowY)) y.push(element)
  }
  return { x, y }
}

export const createEdgeScroll = (node) => {
  const candidates = scrollCandidates(node)
  let frame = null
  let pointer = { x: 0, y: 0 }
  let isRunning = false
  const step = () => {
    const horizontal = candidates.x.find(({ element }) => element.scrollWidth > element.clientWidth)
    const vertical = candidates.y.find((element) => element.scrollHeight > element.clientHeight)
    if (vertical) {
      const { top, bottom } = vertical.getBoundingClientRect()
      const range = vertical.scrollHeight - vertical.clientHeight
      const dy = ask('scrollStep', { pointer: pointer.y, start: top, end: bottom, scroll: vertical.scrollTop, range, isReversed: false })
      if (dy !== 0) vertical.scrollTop += dy
    }
    if (horizontal) {
      const { element, isRtl } = horizontal
      const { left, right } = element.getBoundingClientRect()
      const range = element.scrollWidth - element.clientWidth
      const dx = ask('scrollStep', { pointer: pointer.x, start: left, end: right, scroll: element.scrollLeft, range, isReversed: isRtl })
      if (dx !== 0) element.scrollLeft += dx
    }
    if (isRunning) frame = requestAnimationFrame(step)
  }
  return {
    feed(x, y) {
      pointer = { x, y }
      if (isRunning || candidates.x.length + candidates.y.length === 0) return
      isRunning = true
      frame = requestAnimationFrame(step)
    },
    stop() {
      isRunning = false
      if (frame !== null) cancelAnimationFrame(frame)
      frame = null
    },
  }
}
