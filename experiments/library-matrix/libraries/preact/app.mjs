import { createComponents } from './components.mjs'
import { hashString, mulberry32 } from './random.mjs'
import { seed } from './store.mjs'

const sampled = 8

const describe = ({ type, target, addedNodes, removedNodes, attributeName }) => {
  if (type === 'childList') return `${target.nodeName}+${addedNodes.length}-${removedNodes.length}`
  if (type === 'attributes') return `${target.nodeName}@${attributeName}`
  return `~${target.data}`
}

export const createRun = (preact) => {
  const { createElement: h, options, render } = preact

  let journal = []
  const App = createComponents(preact, (entry) => { journal.push(entry) })

  // Synchronous rendering as `act` in preact/test-utils does it: Preact hands over its flushes, the
  // driver runs them once the event has been dispatched.
  let rerender = null
  let effects = null
  options.debounceRendering = (flush) => { rerender = flush }
  options.requestAnimationFrame = (flush) => { effects = flush }

  const settle = () => {
    while (rerender !== null || effects !== null) {
      if (rerender !== null) {
        const flush = rerender
        rerender = null
        flush()
      } else {
        const flush = effects
        effects = null
        flush()
      }
    }
  }

  return function run(input) {
    seed(input.seed + input.salt, 1 + input.salt)
    journal = []
    const pick = mulberry32(input.seed)
    const host = document.createElement('div')
    document.body.appendChild(host)
    let mounts = 0
    const mount = () => {
      mounts++
      render(h(App, { size: input.rows, depth: input.depth, breadth: input.breadth, hint: `mount ${mounts}` }), host)
    }
    const clickAny = (selector) => {
      const nodes = host.querySelectorAll(selector)
      if (nodes.length > 0) nodes[Math.floor(pick() * nodes.length)].click()
    }
    const perform = (step) => {
      switch (step) {
        case 'select': return clickAny('.col-md-4 a')
        case 'remove': return clickAny('.col-md-1 a')
        case 'bump': return clickAny('.bump')
        case 'toggle': return clickAny('.toggle')
        case 'fuse': return clickAny('.fuse')
        case 'retry': return clickAny('.retry')
        case 'type': {
          const field = host.querySelector('#text')
          field.value += input.text
          return field.dispatchEvent(new Event('input', { bubbles: true }))
        }
        case 'render': return mount()
        case 'remount':
          render(null, host)
          return mount()
        default: return host.querySelector('#' + step).click()
      }
    }

    const out = []
    const observer = new MutationObserver(() => {})
    if (input.detail) observer.observe(host, { attributes: true, characterData: true, childList: true, subtree: true })
    const report = (before) => {
      const rows = host.querySelector('tbody').children
      const text = (index) => rows[index].textContent
      const kept = before.filter(([node, id]) => node.isConnected && node.firstChild.textContent === id).length
      const line = [rows.length, kept, host.querySelectorAll('.danger').length, journal.length]
      if (rows.length > 0) line.push(text(0), text(Math.floor(rows.length / 2)), text(rows.length - 1))
      out.push(line)
      if (input.detail) out.push(host.innerHTML, observer.takeRecords().map(describe).join(' '))
    }
    const sampleRows = () => {
      const rows = host.querySelector('tbody').children
      const nodes = []
      for (let i = 0; i < sampled && i < rows.length; i++) {
        const node = rows[Math.floor(i * rows.length / sampled)]
        nodes.push([node, node.firstChild.textContent])
      }
      return nodes
    }

    try {
      mount()
      settle()
      report([])
      for (let repeat = 0; repeat < input.repeat; repeat++) {
        for (const step of input.script) {
          const before = sampleRows()
          perform(step)
          settle()
          report(before)
        }
      }
      out.push(hashString(0, host.innerHTML))
    } finally {
      render(null, host)
      settle()
      observer.disconnect()
      host.remove()
    }
    out.push([host.childNodes.length, journal.length, journal.reduce(hashString, 0)])
    if (input.detail) out.push(journal)
    return out
  }
}
