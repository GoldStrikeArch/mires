import { emptyTable, reduce, sample } from './store.mjs'

const commands = ['create', 'append', 'update', 'edit', 'shuffle', 'swap', 'insert', 'drop', 'reverse', 'clear']
const allGroups = [0, 1, 2, 3, 4, 5, 6]
const fuses = ['render', 'layout', 'effect']

// `record` keeps the journal of effects, lifecycles and refs that the driver reports.
export const createComponents = (preact, record) => {
  const { createElement: h, Component, Fragment, createContext } = preact
  const { useCallback, useContext, useEffect, useLayoutEffect, useMemo, useReducer, useRef, useState } = preact

  const Theme = createContext('light')

  const Button = ({ id, press }) => h('button', { type: 'button', className: 'btn', id, onClick: press }, id)

  const Toolbar = ({ size, dispatch, toggleTheme }) => h('div', { className: 'toolbar' },
    commands.map((type) => h(Button, { key: type, id: type, press: () => dispatch({ type, count: size }) })),
    h(Button, { id: 'theme', press: toggleTheme }))

  class Row extends Component {
    shouldComponentUpdate(next) {
      return next.item !== this.props.item || next.selected !== this.props.selected
    }

    render({ item, selected, dispatch }) {
      return h('tr', { className: selected ? 'danger' : '' },
        h('td', { className: 'col-md-1' }, String(item.id)),
        h('td', { className: 'col-md-4' },
          h('a', { onClick: () => dispatch({ type: 'select', id: item.id }) }, item.label)),
        h('td', { className: 'col-md-1' },
          h('a', { onClick: () => dispatch({ type: 'remove', id: item.id }) },
            h('span', { className: 'glyphicon glyphicon-remove', 'aria-hidden': 'true' }))),
        h('td', { className: 'col-md-6' }))
    }
  }

  // An array with keys, text, holes and an unkeyed nested list whose element types change.
  const Stats = ({ count, selected }) => [
    h('b', { key: 'count' }, String(count)),
    ' rows',
    selected !== 0 ? h('i', { key: 'selected', title: selected % 2 === 0 ? 'even' : null }, 'row ', String(selected)) : null,
    count % 2 === 1,
    String(count + selected).split('').map((digit) => h(Number(digit) % 2 === 0 ? 'u' : 's', null, digit)),
  ]

  const Branch = ({ path, depth, breadth }) => {
    const theme = useContext(Theme)
    const [open, setOpen] = useState(depth > 1)
    const [count, add] = useReducer((n, step) => n + step, 0)
    const button = useRef(null)
    const label = useMemo(() => `${path}/${count}`, [path, count])
    const bump = useCallback(() => {
      add(1)
      add(depth)
    }, [depth])
    useLayoutEffect(() => {
      record(`${open ? 'open' : 'shut'} ${path}`)
      return () => record(`toggle ${path}`)
    }, [path, open])
    useEffect(() => {
      button.current.title = label
      record(`count ${label}`)
      return () => record(`leave ${label}`)
    }, [label])
    const children = []
    if (open && depth > 0) {
      for (let i = 0; i < breadth; i++) {
        children.push(h(Branch, { key: i, path: `${path}.${i}`, depth: depth - 1, breadth }))
      }
    }
    return h('li', { className: theme, style: { paddingLeft: `${depth * 8}px`, '--level': String(depth), color: open ? 'green' : null } },
      h('button', { type: 'button', className: 'bump', ref: button, onClick: bump }, label),
      h('a', { className: 'toggle', 'aria-expanded': open, onClick: () => setOpen((value) => !value) }, open ? '-' : '+'),
      children.length > 0 && h('ul', null, children))
  }

  class Form extends Component {
    constructor(props, context) {
      super(props, context)
      this.state = { text: '', checked: false, edits: 0 }
    }

    componentDidMount() {
      record('form mounted')
    }

    componentDidUpdate(props, state) {
      record(`form ${props.hint} ${state.edits} > ${this.props.hint} ${this.state.edits}`)
    }

    componentWillUnmount() {
      record('form unmounted')
    }

    render({ hint }, { text, checked, edits }) {
      return h(Fragment, null,
        h('input', {
          id: 'text',
          type: 'text',
          placeholder: hint,
          value: text,
          onInput: (event) => {
            this.setState({ text: event.target.value + '!' })
            this.setState((state) => ({ edits: state.edits + 1 }))
          },
        }),
        h('input', {
          id: 'check',
          type: 'checkbox',
          checked,
          onChange: () => this.setState((state) => ({ checked: !state.checked }), () => record('checked')),
        }),
        h('label', {
          id: 'force',
          tabIndex: edits,
          style: checked ? 'color: red' : { color: 'blue', fontWeight: 'bold' },
          onClick: checked ? null : () => this.forceUpdate(() => record('forced')),
        }, text),
        checked ? h('svg', { className: 'mark', viewBox: '0 0 8 8' }, h('path', { d: 'M1 4l2 2 4-4' })) : null)
    }
  }

  const Ghost = () => null

  const trace = (list) => {
    record(list ? 'list attached' : 'list detached')
  }

  // Keyed fragments of zero to three nodes, sampled and reordered by a click.
  const Groups = () => {
    const [order, setOrder] = useState(allGroups)
    return h('dl', { ref: trace },
      h('button', { type: 'button', id: 'mix', onClick: () => setOrder(sample(allGroups, 2)) }, 'mix'),
      order.map((group) => h(Fragment, { key: group },
        group % 4 === 1 ? h(Ghost, null) : h('dt', null, `term ${group}`),
        group % 3 === 0 ? null : h('dd', null, `text ${group}`),
        group % 2 === 0 && `(${group})`)),
      h('hr', {
        ref: () => {
          record(`rule after ${order.length}`)
          return () => record(`no rule after ${order.length}`)
        },
      }))
  }

  class Boundary extends Component {
    constructor(props, context) {
      super(props, context)
      this.state = { error: null }
    }

    static getDerivedStateFromError(error) {
      return { error: error.message }
    }

    componentDidCatch(error) {
      record(`caught ${error.message}`)
    }

    render({ children }, { error }) {
      return error === null ? children : h('p', { role: 'alert' }, error,
        h('button', { type: 'button', className: 'retry', onClick: () => this.setState({ error: null }) }, 'retry'))
    }
  }

  const Fuse = ({ kind }) => {
    const [heat, setHeat] = useState(0)
    const blow = (at) => {
      if (at === kind && heat === 2) throw new Error(`${kind} fuse`)
    }
    blow('render')
    useLayoutEffect(() => blow('layout'), [heat])
    useEffect(() => blow('effect'), [heat])
    return h('button', { type: 'button', className: 'fuse', onClick: () => setHeat((value) => value + 1) }, `${kind} ${heat}`)
  }

  const App = ({ size, depth, breadth, hint }) => {
    const [theme, setTheme] = useState('light')
    const [{ rows, selected }, dispatch] = useReducer(reduce, emptyTable)
    const toggleTheme = useCallback(() => setTheme((value) => value === 'light' ? 'dark' : 'light'), [])
    const toolbar = useMemo(() => h(Toolbar, { size, dispatch, toggleTheme }), [size])
    return h(Theme.Provider, { value: theme },
      h('div', { className: 'container' },
        toolbar,
        h('p', null, h(Stats, { count: rows.length, selected })),
        h('table', { className: 'table table-hover table-striped test-data' },
          h('tbody', null, rows.map((item) => h(Row, { key: item.id, item, selected: item.id === selected, dispatch })))),
        h('ul', { className: 'tree' }, h(Branch, { path: '0', depth, breadth })),
        h(Form, { hint }),
        h(Groups, null),
        fuses.map((kind) => h(Boundary, { key: kind }, h(Fuse, { kind })))))
  }

  return App
}
