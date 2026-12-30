// Applies the DOM operations of src/World.elm. DOM nodes go by the numbers that Elm gives them.

let nodes = []
let fire = null
let currentEvent = null
const listeners = new Map()

// 0 is the container. `onEvent` gets the events of the listeners that Elm adds.
export function open(container, onEvent) {
  nodes = [container]
  fire = onEvent
}

// One listener per handler name for all nodes, as Preact has one proxy.
function listenerFor(name) {
  let listener = listeners.get(name)
  if (!listener) {
    listener = (event) => {
      currentEvent = event
      fire({ dom: event.currentTarget.matrixId, name, dispatched: event.dispatched ?? null, value: event.target.value ?? '' })
    }
    listeners.set(name, listener)
  }
  return listener
}

const nodeOrNull = (id) => id === null ? null : nodes[id]

const operations = {
  createText(id, parent, text) {
    nodes[id] = nodes[parent].ownerDocument.createTextNode(text)
  },
  createElement(id, parent, namespace, tag) {
    nodes[id] = nodes[parent].ownerDocument.createElementNS(namespace, tag, nodes[parent])
    nodes[id].matrixId = id
  },
  insertBefore(parent, id, before) {
    nodes[parent].insertBefore(nodes[id], nodeOrNull(before))
  },
  moveBefore(parent, id, before) {
    nodes[parent].moveBefore(nodes[id], nodeOrNull(before))
  },
  remove(id) {
    nodes[id].remove()
  },
  setData(id, text) {
    nodes[id].data = text
  },
  // `attribute` is null where Preact removes it.
  assign(id, name, value, attribute) {
    const node = nodes[id]
    if (name in node) {
      try {
        node[name] = value
        return
      } catch {
        // A read-only property: Preact falls back to the attribute too.
      }
    }
    if (attribute === null) node.removeAttribute(name)
    else node.setAttribute(name, attribute)
  },
  setAttribute(id, name, value) {
    nodes[id].setAttribute(name, value)
  },
  removeAttribute(id, name) {
    nodes[id].removeAttribute(name)
  },
  setCssText(id, css) {
    nodes[id].style.cssText = css
  },
  setCustomStyle(id, name, value) {
    nodes[id].style.setProperty(name, value)
  },
  assignStyle(id, name, value) {
    nodes[id].style[name] = value
  },
  syncValue(id, value) {
    if (value !== nodes[id].value) nodes[id].value = value
  },
  syncChecked(id, checked) {
    if (checked !== nodes[id].checked) nodes[id].checked = checked
  },
  addListener(id, event, name, capture) {
    nodes[id].addEventListener(event, listenerFor(name), capture)
  },
  removeListener(id, event, name, capture) {
    nodes[id].removeEventListener(event, listenerFor(name), capture)
  },
  setTitle(id, title) {
    nodes[id].title = title
  },
  stampEvent(time) {
    currentEvent.dispatched = time
  },
}

export function apply(ops) {
  for (const [name, ...values] of ops) operations[name](...values)
}
