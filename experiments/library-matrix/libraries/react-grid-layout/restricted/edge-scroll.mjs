// src/react/components/edgeScroll.ts without touchcancel.
const EDGE_THRESHOLD = 50
const SCROLL_STEP = 12
const scrolls = (overflow) => overflow === 'auto' || overflow === 'scroll'

const scrollCandidates = (node) => {
  const x = []
  const y = []
  for (let el = node; el; el = el.parentElement) {
    const { overflowX, overflowY, direction } = window.getComputedStyle(el)
    if (scrolls(overflowX)) x.push({ el, rtl: direction === 'rtl' })
    if (scrolls(overflowY)) y.push(el)
  }
  return { x, y }
}
const axisStep = (pointer, start, end, scroll, minScroll, maxScroll) => {
  if (pointer < start + EDGE_THRESHOLD && scroll > minScroll) return -SCROLL_STEP
  if (pointer > end - EDGE_THRESHOLD && scroll < maxScroll) return SCROLL_STEP
  return 0
}

export const createEdgeScrollController = (node) => {
  const candidates = scrollCandidates(node)
  let rafId = null
  let lastX = 0
  let lastY = 0
  let running = false
  const step = () => {
    const xEntry = candidates.x.find(({ el }) => el.scrollWidth > el.clientWidth)
    const y = candidates.y.find((el) => el.scrollHeight > el.clientHeight)
    if (y) {
      const rect = y.getBoundingClientRect()
      const dy = axisStep(lastY, rect.top, rect.bottom, y.scrollTop, 0, y.scrollHeight - y.clientHeight)
      if (dy !== 0) y.scrollTop += dy
    }
    if (xEntry) {
      const { el: x, rtl } = xEntry
      const rect = x.getBoundingClientRect()
      const range = x.scrollWidth - x.clientWidth
      const dx = axisStep(lastX, rect.left, rect.right, x.scrollLeft, rtl ? -range : 0, rtl ? 0 : range)
      if (dx !== 0) x.scrollLeft += dx
    }
    if (running) rafId = requestAnimationFrame(step)
  }
  return {
    feed(clientX, clientY) {
      lastX = clientX
      lastY = clientY
      if (running || candidates.x.length + candidates.y.length === 0) return
      running = true
      rafId = requestAnimationFrame(step)
    },
    stop() {
      running = false
      if (rafId !== null) cancelAnimationFrame(rafId)
      rafId = null
    },
  }
}
