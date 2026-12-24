import Elm from 'elm-program'
import { memo, useReducer } from 'react'
import { jsx, jsxs } from 'react/jsx-runtime'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'

// The React half of the port: the four components and the click driver. State, generator, reducer
// and row values live in src/Main.elm.

let ports
let answer

// Elm answers inside the send (see languages/elm/build.mjs).
function ask(port, message) {
  answer = undefined
  port.send(message)
  if (answer === undefined) throw new Error('the Elm worker did not respond synchronously')
  return answer
}

function connect() {
  ports = Elm.Main.init().ports
  const receive = (value) => { answer = value }
  ports.table.subscribe(receive)
  ports.picked.subscribe(receive)
}

const listReducer = (_, action) => ask(ports.action, action)

// Elm keeps each row's encoded value in its model, so an unchanged row arrives as the same object.
const Row = memo(({ selected, item, dispatch }) => jsxs('tr', { className: selected ? 'danger' : '', children: [
  jsx('td', { className: 'col-md-1', children: item.id }),
  jsx('td', { className: 'col-md-4', children: jsx('a', { onClick: () => dispatch({ type: 'SELECT', id: item.id }), children: item.label }) }),
  jsx('td', { className: 'col-md-1', children: jsx('a', {
    onClick: () => dispatch({ type: 'REMOVE', id: item.id }),
    children: jsx('span', { className: 'glyphicon glyphicon-remove', 'aria-hidden': 'true' }),
  }) }),
  jsx('td', { className: 'col-md-6' }),
] }), (prev, next) => prev.selected === next.selected && prev.item === next.item)

const Button = ({ id, cb, title }) => jsx('div', { className: 'col-sm-6 smallpad', children:
  jsx('button', { type: 'button', className: 'btn btn-primary btn-block', id, onClick: cb, children: title }) })

const Jumbotron = memo(({ dispatch }) => jsx('div', { className: 'jumbotron', children:
  jsxs('div', { className: 'row', children: [
    jsx('div', { className: 'col-md-6', children: jsx('h1', { children: 'React Hooks keyed' }) }),
    jsx('div', { className: 'col-md-6', children: jsxs('div', { className: 'row', children: [
      jsx(Button, { id: 'run', title: 'Create 1,000 rows', cb: () => dispatch({ type: 'RUN' }) }),
      jsx(Button, { id: 'runlots', title: 'Create 10,000 rows', cb: () => dispatch({ type: 'RUN_LOTS' }) }),
      jsx(Button, { id: 'add', title: 'Append 1,000 rows', cb: () => dispatch({ type: 'ADD' }) }),
      jsx(Button, { id: 'update', title: 'Update every 10th row', cb: () => dispatch({ type: 'UPDATE' }) }),
      jsx(Button, { id: 'clear', title: 'Clear', cb: () => dispatch({ type: 'CLEAR' }) }),
      jsx(Button, { id: 'swaprows', title: 'Swap Rows', cb: () => dispatch({ type: 'SWAP_ROWS' }) }),
    ] }) }),
  ] }) }), () => true)

const Main = ({ initial }) => {
  const [{ data, selected }, dispatch] = useReducer(listReducer, initial)
  return jsxs('div', { className: 'container', children: [
    jsx(Jumbotron, { dispatch }),
    jsx('table', { className: 'table table-hover table-striped test-data', children:
      jsx('tbody', { children: data.map((item) => jsx(Row, { item, selected: selected === item.id, dispatch }, item.id)) }) }),
    jsx('span', { className: 'preloadicon glyphicon glyphicon-remove', 'aria-hidden': 'true' }),
  ] })
}

export function run(input) {
  connect()
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  const click = (node) => flushSync(() => node.click())
  const out = []
  try {
    const initial = ask(ports.action, { type: 'START', seed: input.seed, salt: input.salt, rows: input.rows })
    flushSync(() => root.render(jsx(Main, { initial })))
    if (input.detail) out.push(host.innerHTML)
    const body = host.querySelector('tbody')
    for (let repeat = 0; repeat < input.repeat; repeat++) {
      for (const op of input.script) {
        if (op === 'select' || op === 'remove') {
          const count = body.childElementCount
          if (count > 0) click(body.children[ask(ports.pick, count)].querySelectorAll('a')[op === 'select' ? 0 : 1])
        } else click(host.querySelector('#' + op))
        const count = body.childElementCount
        const text = (index) => body.children[index].textContent
        out.push(count === 0 ? [0] : [count, text(0), text(Math.floor(count / 2)), text(count - 1), body.querySelectorAll('.danger').length])
        if (input.detail) out.push(host.innerHTML)
      }
    }
    return out
  } finally {
    flushSync(() => root.unmount())
    host.remove()
    ports = undefined
    answer = undefined
  }
}
