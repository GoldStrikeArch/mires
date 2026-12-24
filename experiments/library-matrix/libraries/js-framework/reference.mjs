// The keyed `react-hooks` entry of js-framework-benchmark (Apache-2.0), with its JSX written as the
// jsx() calls it compiles to, `Math.random` replaced by a seeded generator and the row counts taken
// from the input. `run` drives it with real click events.
import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'

const { memo, useReducer } = React
const { jsx, jsxs } = JsxRuntime

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}

let next = mulberry32(0)
let nextId = 1
let rows = 1000

const random = (max) => Math.round(next() * 1000) % max

const A = ['pretty', 'large', 'big', 'small', 'tall', 'short', 'long', 'handsome', 'plain', 'quaint', 'clean',
  'elegant', 'easy', 'angry', 'crazy', 'helpful', 'mushy', 'odd', 'unsightly', 'adorable', 'important', 'inexpensive',
  'cheap', 'expensive', 'fancy']
const C = ['red', 'yellow', 'blue', 'green', 'pink', 'brown', 'purple', 'brown', 'white', 'black', 'orange']
const N = ['table', 'chair', 'house', 'bbq', 'desk', 'car', 'pony', 'cookie', 'sandwich', 'burger', 'pizza', 'mouse',
  'keyboard']

const buildData = (count) => {
  const data = new Array(count)
  for (let i = 0; i < count; i++) {
    data[i] = { id: nextId++, label: `${A[random(A.length)]} ${C[random(C.length)]} ${N[random(N.length)]}` }
  }
  return data
}

const initialState = { data: [], selected: 0 }

const listReducer = (state, action) => {
  const { data, selected } = state
  switch (action.type) {
    case 'RUN':
      return { data: buildData(rows), selected: 0 }
    case 'RUN_LOTS':
      return { data: buildData(rows * 10), selected: 0 }
    case 'ADD':
      return { data: data.concat(buildData(rows)), selected }
    case 'UPDATE': {
      const newData = data.slice(0)
      for (let i = 0; i < newData.length; i += 10) {
        const r = newData[i]
        newData[i] = { id: r.id, label: r.label + ' !!!' }
      }
      return { data: newData, selected }
    }
    case 'CLEAR':
      return { data: [], selected: 0 }
    case 'SWAP_ROWS': {
      const newdata = [...data]
      if (data.length > rows - 2) {
        const d1 = newdata[1]
        const d998 = newdata[rows - 2]
        newdata[1] = d998
        newdata[rows - 2] = d1
      }
      return { data: newdata, selected }
    }
    case 'REMOVE': {
      const idx = data.findIndex((d) => d.id === action.id)
      return { data: [...data.slice(0, idx), ...data.slice(idx + 1)], selected }
    }
    case 'SELECT':
      return { data, selected: action.id }
    default:
      return state
  }
}

const Row = memo(({ selected, item, dispatch }) => jsxs('tr', { className: selected ? 'danger' : '', children: [
  jsx('td', { className: 'col-md-1', children: item.id }),
  jsx('td', { className: 'col-md-4', children: jsx('a', { onClick: () => dispatch({ type: 'SELECT', id: item.id }), children: item.label }) }),
  jsx('td', { className: 'col-md-1', children: jsx('a', {
    onClick: () => dispatch({ type: 'REMOVE', id: item.id }),
    children: jsx('span', { className: 'glyphicon glyphicon-remove', 'aria-hidden': 'true' }),
  }) }),
  jsx('td', { className: 'col-md-6' }),
] }), (prevProps, nextProps) => prevProps.selected === nextProps.selected && prevProps.item === nextProps.item)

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

const Main = () => {
  const [{ data, selected }, dispatch] = useReducer(listReducer, initialState)
  return jsxs('div', { className: 'container', children: [
    jsx(Jumbotron, { dispatch }),
    jsx('table', { className: 'table table-hover table-striped test-data', children:
      jsx('tbody', { children: data.map((item) => jsx(Row, { item, selected: selected === item.id, dispatch }, item.id)) }) }),
    jsx('span', { className: 'preloadicon glyphicon glyphicon-remove', 'aria-hidden': 'true' }),
  ] })
}

export function run(input) {
  next = mulberry32(input.seed + input.salt)
  nextId = 1 + input.salt
  rows = input.rows
  const pick = mulberry32(input.seed)
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = ReactDOMClient.createRoot(host)
  const click = (node) => ReactDOM.flushSync(() => node.click())
  const out = []
  try {
    ReactDOM.flushSync(() => root.render(jsx(Main, {})))
    if (input.detail) out.push(host.innerHTML)
    const body = host.querySelector('tbody')
    for (let repeat = 0; repeat < input.repeat; repeat++) {
      for (const op of input.script) {
        if (op === 'select' || op === 'remove') {
          const count = body.childElementCount
          if (count > 0) click(body.children[Math.floor(pick() * count)].querySelectorAll('a')[op === 'select' ? 0 : 1])
        } else click(host.querySelector('#' + op))
        const count = body.childElementCount
        const text = (index) => body.children[index].textContent
        out.push(count === 0 ? [0] : [count, text(0), text(Math.floor(count / 2)), text(count - 1), body.querySelectorAll('.danger').length])
        if (input.detail) out.push(host.innerHTML)
      }
    }
    return out
  } finally {
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
  }
}
