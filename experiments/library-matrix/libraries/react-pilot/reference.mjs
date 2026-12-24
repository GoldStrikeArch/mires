import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'

const { memo, useCallback, useEffect, useRef, useState } = React
const { jsx, jsxs } = JsxRuntime

let effects = 0

const Item = memo(({ id, active, select }) => jsxs('li', {
  className: active ? 'active' : '',
  onClick: () => select(id),
  children: ['item ', id],
}))

const App = ({ count }) => {
  const [clicks, setClicks] = useState(0)
  const [selected, setSelected] = useState(-1)
  const select = useCallback((id) => setSelected(id), [])
  const button = useRef(null)
  useEffect(() => {
    effects++
    button.current.title = 'clicked ' + clicks
  }, [clicks])
  const items = []
  for (let id = 0; id < count + clicks; id++) items.push(jsx(Item, { id, active: id === selected, select }, id))
  return jsxs('div', { children: [
    jsx('button', { ref: button, onClick: () => setClicks((n) => n + 1), children: clicks }),
    jsx('ul', { style: { height: count + 'px' }, children: items }),
  ] })
}

export function run(input) {
  effects = 0
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = ReactDOMClient.createRoot(host)
  try {
    ReactDOM.flushSync(() => root.render(jsx(App, { count: input.count })))
    const out = [host.innerHTML]
    for (let i = 0; i < input.clicks; i++) {
      ReactDOM.flushSync(() => host.querySelector('button').click())
      const items = host.querySelectorAll('li')
      ReactDOM.flushSync(() => items[(i * 7) % items.length].click())
      out.push([items.length, host.querySelector('.active').textContent])
    }
    out.push(host.innerHTML, effects)
    return out
  } finally {
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
  }
}
