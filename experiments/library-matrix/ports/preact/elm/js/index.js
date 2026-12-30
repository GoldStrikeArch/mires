// The driver of libraries/preact/app.mjs. Elm renders; this file clicks and reads the DOM.
import Elm from 'elm-program'
import { apply, open } from './dom.js'

const sampled = 8

let ports = null
let answer

// Elm answers inside `send`.
function ask(type, fields) {
  if (ports === null) {
    ports = Elm.Main.init().ports
    ports.response.subscribe((value) => { answer = value })
  }
  answer = undefined
  ports.request.send({ type, ...fields })
  if (answer === undefined) throw new Error(`no answer to ${type}`)
  return answer
}

// The operations stand even when a component has thrown.
function operate(type, fields) {
  const { ops, journaled, error } = ask(type, fields)
  apply(ops)
  if (error !== null) throw new Error(error)
  return journaled
}

const describe = ({ type, target, addedNodes, removedNodes, attributeName }) => {
  if (type === 'childList') return `${target.nodeName}+${addedNodes.length}-${removedNodes.length}`
  if (type === 'attributes') return `${target.nodeName}@${attributeName}`
  return `~${target.data}`
}

export function run(input) {
  const host = document.createElement('div')
  document.body.appendChild(host)
  open(host, (event) => operate('fire', event))
  operate('start', { input, canMove: 'moveBefore' in host })

  const clickAny = (selector) => {
    const nodes = host.querySelectorAll(selector)
    if (nodes.length > 0) nodes[ask('pick', { limit: nodes.length }).index].click()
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
      case 'render': return operate('mount')
      case 'remount':
        operate('unmount')
        return operate('mount')
      default: return host.querySelector('#' + step).click()
    }
  }

  const out = []
  const observer = new MutationObserver(() => {})
  if (input.detail) observer.observe(host, { attributes: true, characterData: true, childList: true, subtree: true })
  const report = (before, journaled) => {
    const rows = host.querySelector('tbody').children
    const text = (index) => rows[index].textContent
    const kept = before.filter(([node, id]) => node.isConnected && node.firstChild.textContent === id).length
    const line = [rows.length, kept, host.querySelectorAll('.danger').length, journaled]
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
    operate('mount')
    report([], operate('settle'))
    for (let repeat = 0; repeat < input.repeat; repeat++) {
      for (const step of input.script) {
        const before = sampleRows()
        perform(step)
        report(before, operate('settle'))
      }
    }
    out.push(ask('hash', { text: host.innerHTML }).hash)
  } finally {
    operate('unmount')
    operate('settle')
    observer.disconnect()
    host.remove()
  }
  const { hash, journal } = ask('journal')
  out.push([host.childNodes.length, journal.length, hash])
  if (input.detail) out.push(journal)
  return out
}
