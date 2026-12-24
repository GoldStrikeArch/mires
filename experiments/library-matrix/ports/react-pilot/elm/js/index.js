import Elm from 'elm-program'
import { memo, useCallback, useEffect, useRef, useState } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'

let app
let view
let effects = 0

// Sends one message to Elm and returns its next view model.
function send(message) {
  if (!app) {
    app = Elm.Main.init()
    app.ports.response.subscribe((value) => { view = value })
  }
  view = undefined
  app.ports.request.send(message)
  if (view === undefined) throw new Error('the Elm worker did not respond synchronously')
  return view
}

const Item = memo(({ id, active, select }) => jsxs('li', {
  className: active ? 'active' : '',
  onClick: () => select(id),
  children: ['item ', id],
}))

const App = ({ initial }) => {
  const [model, setModel] = useState(initial)
  const select = useCallback((id) => setModel(send({ type: 'select', id })), [])
  const button = useRef(null)
  useEffect(() => {
    effects++
    button.current.title = model.title
  }, [model.title])
  return jsxs('div', { children: [
    jsx('button', { ref: button, onClick: () => setModel(send({ type: 'click' })), children: model.clicks }),
    jsx('ul', { style: { height: model.height }, children: model.items.map(({ id, active }) => jsx(Item, { id, active, select }, id)) }),
  ] })
}

export function run(input) {
  effects = 0
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  try {
    const initial = send({ type: 'start', count: input.count })
    flushSync(() => root.render(jsx(App, { initial })))
    const out = [host.innerHTML]
    for (let i = 0; i < input.clicks; i++) {
      flushSync(() => host.querySelector('button').click())
      const items = host.querySelectorAll('li')
      flushSync(() => items[(i * 7) % items.length].click())
      out.push([items.length, host.querySelector('.active').textContent])
    }
    out.push(host.innerHTML, effects)
    return out
  } finally {
    flushSync(() => root.unmount())
    host.remove()
  }
}
