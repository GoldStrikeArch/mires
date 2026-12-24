import Elm from 'elm-program'
import {
  createContext, memo, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore,
} from 'react'
import { Fragment, jsx, jsxs } from 'react/jsx-runtime'
import { flushSync } from 'react-dom'
import { createRoot } from 'react-dom/client'

// The React half of the port: the components, their subscriptions and the click driver, copied from
// libraries/react-flow/reference.mjs. The stores' data, every @xyflow/system function, the
// application's nodes and edges and the driver's choices live in src/*.elm.

let port
let answer

// Elm answers inside the send (see languages/elm/build.mjs).
function ask(message) {
  answer = undefined
  port.send(message)
  if (answer === undefined) throw new Error('the Elm worker did not respond synchronously')
  return answer
}

function connect() {
  const { request, reply } = Elm.Main.init().ports
  port = request
  reply.subscribe((value) => { answer = value })
}

const classes = (names) => names.filter(Boolean).join(' ')

// store/pubsub.ts
const subscribeTo = (listeners, id, listener) => {
  let set = listeners.get(id)
  if (!set) listeners.set(id, (set = new Set()))
  set.add(listener)
  return () => {
    set.delete(listener)
    if (set.size === 0) listeners.delete(id)
  }
}
const publish = (listeners, updated) => {
  for (const { id } of updated) {
    const set = listeners.get(id)
    if (set) for (const listener of set) listener()
  }
}

// zustand's vanilla store
const createStore = (initial) => {
  let state = initial
  const listeners = new Set()
  return {
    getState: () => state,
    setState: (partial) => {
      const previous = state
      state = { ...state, ...partial }
      for (const listener of listeners) listener(state, previous)
    },
    subscribe: (listener) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
  }
}

// store/index.ts. The lookups hold Elm's encoded elements by id, for the snapshots only: Elm sends
// the elements that changed, and null for one that is gone.
const refresh = (lookup, updated) => {
  for (const { id, value } of updated) {
    if (value === null) lookup.delete(id)
    else lookup.set(id, value)
  }
}
const createStores = (viewport) => {
  const viewportStore = createStore(viewport)
  const nodesStore = createStore({ nodeLookup: new Map() })
  const edgesStore = createStore({ edgeLookup: new Map() })
  const connectionStore = createStore({ fromHandle: null, toHandle: null, inProgress: false })
  const pubSub = { nodes: new Map(), edges: new Map(), handles: new Map() }
  const emitNodeChanges = (changes) => { if (changes) optionsStore.getState().onNodesChange?.() }
  const emitEdgeChanges = (changes) => { if (changes) optionsStore.getState().onEdgesChange?.() }
  const optionsStore = createStore({
    rfId: '1', noPanClassName: 'nopan', nodesDraggable: true, nodesConnectable: true, elementsSelectable: true,
    nodesFocusable: true, edgesFocusable: true, connectionMode: 'strict', onNodesChange: undefined, onEdgesChange: undefined,
    setNodes: () => {
      const { hasSubflows, updated } = ask({ type: 'setNodes' })
      if (hasSubflows) throw new Error('sub-flows are outside this port')
      refresh(nodesStore.getState().nodeLookup, updated)
      nodesStore.setState({})
      publish(pubSub.nodes, updated)
    },
    setEdges: () => {
      const { updated } = ask({ type: 'setEdges' })
      refresh(edgesStore.getState().edgeLookup, updated)
      edgesStore.setState({})
      publish(pubSub.edges, updated)
    },
    updateNodePositions: (dragging) => emitNodeChanges(ask({ type: 'updateNodePositions', dragging }).nodes),
    addSelectedNodes: (ids) => {
      const { nodes, edges } = ask({ type: 'addSelectedNodes', ids })
      emitNodeChanges(nodes)
      emitEdgeChanges(edges)
    },
    addSelectedEdges: (ids) => {
      const { nodes, edges } = ask({ type: 'addSelectedEdges', ids })
      emitEdgeChanges(edges)
      emitNodeChanges(nodes)
    },
  })
  return { optionsStore, viewportStore, nodesStore, edgesStore, connectionStore, pubSub }
}

// hooks
const StoreContext = createContext(null)
const HandleConfigContext = createContext(null)
const NodeIdContext = createContext(null)
const useStores = () => useContext(StoreContext)
const useStore = (store, selector) => {
  const getSnapshot = useCallback(() => selector(store.getState()), [store, selector])
  return useSyncExternalStore(store.subscribe, getSnapshot, getSnapshot)
}
const sameIds = (a, b) => {
  if (a === undefined || a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false
  return true
}
const useShallowIds = (selector) => {
  const previous = useRef(undefined)
  return (state) => {
    const next = selector(state)
    return sameIds(previous.current, next) ? previous.current : (previous.current = next)
  }
}
const useInternalNode = (id) => {
  const { nodesStore, pubSub } = useStores()
  const getSnapshot = () => nodesStore.getState().nodeLookup.get(id)
  return useSyncExternalStore((listener) => subscribeTo(pubSub.nodes, id, listener), getSnapshot, getSnapshot)
}
const useEdge = (id) => {
  const { edgesStore, pubSub } = useStores()
  const getSnapshot = () => edgesStore.getState().edgeLookup.get(id)
  return useSyncExternalStore((listener) => subscribeTo(pubSub.edges, id, listener), getSnapshot, getSnapshot)
}

// The selectors ask Elm on every call, as the reference computes on every call.
const useVisibleNodeIds = (onlyVisible) => {
  const { viewportStore, nodesStore } = useStores()
  const viewport = useStore(viewportStore, (s) => (onlyVisible ? s : undefined))
  return useStore(nodesStore, useShallowIds(() => ask({ type: 'nodeIds', viewport: viewport ?? null })))
}
const useVisibleEdgeIds = (onlyVisible) => {
  const { viewportStore, nodesStore, edgesStore } = useStores()
  const viewport = useStore(viewportStore, (s) => (onlyVisible ? s : undefined))
  useStore(nodesStore, (s) => (onlyVisible ? s : undefined))
  return useStore(edgesStore, useShallowIds(() => ask({ type: 'edgeIds', viewport: viewport ?? null })))
}

// components/Handle, components/Nodes/DefaultNode
const Handle = memo(({ type, position, isConnectable }) => {
  const { connectionStore, pubSub } = useStores()
  const { rfId, noPanClassName } = useContext(HandleConfigContext)
  const nodeId = useContext(NodeIdContext)
  const getSnapshot = () => connectionStore.getState()
  const connection = useSyncExternalStore((listener) => subscribeTo(pubSub.handles, `${nodeId}-null-${type}`, listener), getSnapshot, getSnapshot)
  const { fromHandle, toHandle, inProgress } = connection
  const isTarget = type === 'target'
  const isEnd = fromHandle === null || fromHandle.type !== type
  return jsx('div', {
    'data-handleid': null,
    'data-nodeid': nodeId,
    'data-handlepos': position,
    'data-id': `${rfId}-${nodeId}-null-${type}`,
    className: classes(['react-flow__handle', `react-flow__handle-${position}`, 'nodrag', noPanClassName, isTarget ? 'target' : 'source',
      isConnectable && 'connectable', 'connectablestart', 'connectableend',
      fromHandle !== null && fromHandle.nodeId === nodeId && fromHandle.type === type && 'connectingfrom',
      toHandle !== null && toHandle.nodeId === nodeId && toHandle.type === type && 'connectingto',
      isConnectable && (!inProgress || isEnd) && 'connectionindicator']),
  })
})

const DefaultNode = ({ data, isConnectable }) => jsxs(Fragment, { children: [
  jsx(Handle, { type: 'target', position: 'top', isConnectable }),
  data.label,
  jsx(Handle, { type: 'source', position: 'bottom', isConnectable }),
] })

// components/NodeWrapper, container/NodeRenderer
const NodeWrapper = memo(({ id, noPanClassName, rfId, nodesDraggable, nodesConnectable, nodesFocusable, elementsSelectable }) => {
  const node = useInternalNode(id)
  const { internals } = node
  const { optionsStore, nodesStore } = useStores()
  const nodeRef = useRef(null)
  const isDraggable = node.draggable ?? nodesDraggable
  const isSelectable = node.selectable ?? elementsSelectable
  const isConnectable = node.connectable ?? nodesConnectable
  const isFocusable = node.focusable ?? nodesFocusable
  const dimensions = ask({ type: 'nodeDimensions', id })
  const onClick = () => {
    if (isSelectable && !nodesStore.getState().nodeLookup.get(id).selected) optionsStore.getState().addSelectedNodes([id])
  }
  return jsx('div', {
    className: classes(['react-flow__node', 'react-flow__node-default', isDraggable && noPanClassName, node.selected && 'selected',
      isSelectable && 'selectable', isDraggable && 'draggable', node.dragging && 'dragging']),
    ref: nodeRef,
    style: {
      zIndex: internals.z,
      transform: `translate(${internals.positionAbsolute.x}px,${internals.positionAbsolute.y}px)`,
      pointerEvents: isSelectable || isDraggable ? 'all' : 'none',
      visibility: dimensions.hasDimensions ? 'visible' : 'hidden',
      width: node.width,
      height: node.height,
    },
    'data-id': id,
    'data-testid': `rf__node-${id}`,
    onClick,
    tabIndex: isFocusable ? 0 : undefined,
    role: isFocusable ? 'group' : undefined,
    'aria-roledescription': 'node',
    'aria-describedby': `react-flow__node-desc-${rfId}`,
    children: jsx(NodeIdContext.Provider, { value: id, children: jsx(DefaultNode, {
      id, data: node.data, type: 'default', positionAbsoluteX: internals.positionAbsolute.x, positionAbsoluteY: internals.positionAbsolute.y,
      selected: node.selected ?? false, selectable: isSelectable, draggable: isDraggable, isConnectable, dragging: node.dragging ?? false,
      zIndex: internals.z, width: dimensions.width, height: dimensions.height,
    }) }),
  })
})

const NodeRenderer = memo(({ onlyRenderVisibleElements }) => {
  const { optionsStore } = useStores()
  const rfId = useStore(optionsStore, (s) => s.rfId)
  const noPanClassName = useStore(optionsStore, (s) => s.noPanClassName)
  const nodesDraggable = useStore(optionsStore, (s) => s.nodesDraggable)
  const nodesConnectable = useStore(optionsStore, (s) => s.nodesConnectable)
  const nodesFocusable = useStore(optionsStore, (s) => s.nodesFocusable)
  const elementsSelectable = useStore(optionsStore, (s) => s.elementsSelectable)
  const nodeIds = useVisibleNodeIds(onlyRenderVisibleElements)
  return jsx('div', { className: 'react-flow__nodes', style: { position: 'absolute', width: '100%', height: '100%', top: 0, left: 0 }, children:
    nodeIds.map((id) => jsx(NodeWrapper, { id, noPanClassName, rfId, nodesDraggable, nodesConnectable, nodesFocusable, elementsSelectable }, id)) })
})

// components/Edges, components/EdgeWrapper, container/EdgeRenderer
const BezierEdge = memo(({ sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, interactionWidth = 20 }) => {
  const path = ask({ type: 'bezierPath', sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition })
  return jsxs(Fragment, { children: [
    jsx('path', { d: path, fill: 'none', className: 'react-flow__edge-path' }),
    jsx('path', { d: path, fill: 'none', strokeOpacity: 0, strokeWidth: interactionWidth, className: 'react-flow__edge-interaction' }),
  ] })
})

const EdgeWrapper = memo(({ id, edgesFocusable, elementsSelectable, noPanClassName, rfId, connectionMode }) => {
  const edge = useEdge(id)
  const isFocusable = edge.focusable ?? edgesFocusable
  const isSelectable = edge.selectable ?? elementsSelectable
  const edgeRef = useRef(null)
  const { optionsStore } = useStores()
  const sourceNode = useInternalNode(edge.source)
  const targetNode = useInternalNode(edge.target)
  const geometry = useMemo(() => {
    if (!sourceNode || !targetNode) return null
    return ask({ type: 'edgeGeometry', id })
  }, [sourceNode, targetNode, edge, id, connectionMode])
  if (geometry === null) return null
  const { zIndex, sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition } = geometry
  return jsx('svg', { style: { zIndex }, children: jsx('g', {
    className: classes(['react-flow__edge', 'react-flow__edge-default', noPanClassName, edge.selected && 'selected', isSelectable && 'selectable']),
    onClick: () => { if (isSelectable) optionsStore.getState().addSelectedEdges([id]) },
    tabIndex: isFocusable ? 0 : undefined,
    role: isFocusable ? 'group' : 'img',
    'aria-roledescription': 'edge',
    'data-id': id,
    'data-testid': `rf__edge-${id}`,
    'aria-label': `Edge from ${edge.source} to ${edge.target}`,
    'aria-describedby': isFocusable ? `react-flow__edge-desc-${rfId}` : undefined,
    ref: edgeRef,
    children: jsx(BezierEdge, {
      id, source: edge.source, target: edge.target, selected: edge.selected, selectable: isSelectable,
      sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, interactionWidth: edge.interactionWidth,
    }),
  }) })
})

const EdgeRenderer = memo(({ onlyRenderVisibleElements }) => {
  const { optionsStore } = useStores()
  const rfId = useStore(optionsStore, (s) => s.rfId)
  const noPanClassName = useStore(optionsStore, (s) => s.noPanClassName)
  const edgesFocusable = useStore(optionsStore, (s) => s.edgesFocusable)
  const elementsSelectable = useStore(optionsStore, (s) => s.elementsSelectable)
  const connectionMode = useStore(optionsStore, (s) => s.connectionMode)
  const edgeIds = useVisibleEdgeIds(onlyRenderVisibleElements)
  return jsx('div', { className: 'react-flow__edges', children:
    edgeIds.map((id) => jsx(EdgeWrapper, { id, edgesFocusable, elementsSelectable, noPanClassName, rfId, connectionMode }, id)) })
})

// container/Viewport: writes the transform to the DOM, so panning alone does not render
const toTransformString = (transform) => `translate(${transform[0]}px,${transform[1]}px) scale(${transform[2]})`
const Viewport = ({ children }) => {
  const { viewportStore } = useStores()
  const viewportRef = useRef(null)
  const [initialTransform] = useState(() => viewportStore.getState().transform)
  useLayoutEffect(() => {
    let previous = null
    const apply = () => {
      const { transform } = viewportStore.getState()
      if (previous && transform[0] === previous[0] && transform[1] === previous[1] && transform[2] === previous[2]) return
      previous = transform
      if (viewportRef.current) viewportRef.current.style.transform = toTransformString(transform)
    }
    apply()
    return viewportStore.subscribe(apply)
  }, [viewportStore])
  return jsx('div', { ref: viewportRef, className: 'react-flow__viewport', style: { transform: toTransformString(initialTransform) }, children })
}

// components/StoreUpdater, components/ReactFlowProvider, container/ReactFlow
const StoreUpdater = ({ nodes, edges, onNodesChange, onEdgesChange }) => {
  const { optionsStore } = useStores()
  const previous = useRef({})
  useEffect(() => {
    const { setNodes, setEdges } = optionsStore.getState()
    if (nodes !== previous.current.nodes) setNodes(nodes)
    if (edges !== previous.current.edges) setEdges(edges)
    if (onNodesChange !== previous.current.onNodesChange) optionsStore.setState({ onNodesChange })
    if (onEdgesChange !== previous.current.onEdgesChange) optionsStore.setState({ onEdgesChange })
    previous.current = { nodes, edges, onNodesChange, onEdgesChange }
  }, [nodes, edges, onNodesChange, onEdgesChange])
  return null
}

const GraphView = memo(({ onlyRenderVisibleElements }) => {
  const { optionsStore } = useStores()
  const rfId = useStore(optionsStore, (s) => s.rfId)
  const noPanClassName = useStore(optionsStore, (s) => s.noPanClassName)
  const config = useMemo(() => ({ rfId, noPanClassName }), [rfId, noPanClassName])
  return jsx(HandleConfigContext.Provider, { value: config, children: jsxs(Viewport, { children: [
    jsx(EdgeRenderer, { onlyRenderVisibleElements }),
    jsx(NodeRenderer, { onlyRenderVisibleElements }),
  ] }) })
})

const ReactFlow = ({ stores, nodes, edges, onNodesChange, onEdgesChange, onlyRenderVisibleElements }) => jsxs(StoreContext.Provider, { value: stores, children: [
  jsx(StoreUpdater, { nodes, edges, onNodesChange, onEdgesChange }),
  jsx('div', { className: 'react-flow', children: jsx(GraphView, { onlyRenderVisibleElements }) }),
] })

// The application: controlled nodes and edges, as in the React Flow documentation. Its state is what
// Elm answers for a new array; Elm applies the pending changes when React runs the updater.
const applyNodeChanges = () => ask({ type: 'applyNodeChanges' })
const updateEdges = () => ask({ type: 'updateEdges' })
const App = ({ initialNodes, initialEdges, handle, stores, onlyRenderVisibleElements }) => {
  const [nodes, setNodes] = useState(initialNodes)
  const [edges, setEdges] = useState(initialEdges)
  const onNodesChange = useCallback(() => setNodes(() => applyNodeChanges()), [])
  const onEdgesChange = useCallback(() => setEdges(() => updateEdges()), [])
  handle.current = { nodes, edges, setNodes, setEdges }
  return jsx(ReactFlow, { stores, nodes, edges, onNodesChange, onEdgesChange, onlyRenderVisibleElements })
}

export function run(input) {
  connect()
  const { seed, salt, nodes, extraEdges, width, height } = input
  const stores = createStores(ask({ type: 'start', seed, salt, nodes, extraEdges, width, height }))
  const { optionsStore, viewportStore } = stores
  const handle = { current: null }
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = createRoot(host)
  const click = (element) => flushSync(() => element.dispatchEvent(new MouseEvent('click', { bubbles: true })))
  const pick = (layer) => layer.children[ask({ type: 'pick', count: layer.childElementCount })]
  const out = []
  try {
    flushSync(() => root.render(jsx(App, { initialNodes: {}, initialEdges: {}, handle, stores, onlyRenderVisibleElements: input.visibleOnly })))
    const viewport = host.querySelector('.react-flow__viewport')
    const [edgeLayer, nodeLayer] = viewport.children
    const look = (op) => {
      const nodeTotal = nodeLayer.childElementCount
      const edgeTotal = edgeLayer.childElementCount
      const nodeTransform = nodeTotal > 0 ? pick(nodeLayer).style.transform : ''
      const edgePath = edgeTotal > 0 ? pick(edgeLayer).querySelector('path').getAttribute('d') : ''
      out.push(ask({ type: 'row', op, nodeTotal, edgeTotal, transform: viewport.style.transform, nodeTransform, edgePath }))
      if (input.detail) out.push(host.innerHTML)
    }
    const setTransform = (state) => flushSync(() => viewportStore.setState(state))

    look('mount')
    for (let step = 0; step < input.steps; step++) {
      const op = input.script[step % input.script.length]
      switch (op) {
        case 'drag': {
          const index = ask({ type: 'dragSelected', count: nodeLayer.childElementCount })
          if (index !== null) ask({ type: 'dragNode', id: nodeLayer.children[index].getAttribute('data-id') })
          for (let tick = input.ticks; tick >= 0; tick--) {
            ask({ type: 'moveItems' })
            flushSync(() => optionsStore.getState().updateNodePositions(tick > 0))
          }
          break
        }
        case 'select':
          if (nodeLayer.childElementCount > 0) click(pick(nodeLayer))
          break
        case 'edge':
          if (edgeLayer.childElementCount > 0) click(pick(edgeLayer).querySelector('.react-flow__edge-interaction'))
          break
        case 'pan':
          for (let tick = 0; tick < input.ticks; tick++) setTransform(ask({ type: 'pan' }))
          break
        case 'zoom':
          setTransform(ask({ type: 'zoom' }))
          break
        case 'label':
          ask({ type: 'label' })
          flushSync(() => handle.current.setNodes(() => applyNodeChanges()))
          break
        case 'add':
          ask({ type: 'add' })
          flushSync(() => {
            handle.current.setNodes(() => applyNodeChanges())
            handle.current.setEdges(() => updateEdges())
          })
          break
        case 'remove':
          if (ask({ type: 'remove' })) {
            flushSync(() => {
              handle.current.setNodes(() => applyNodeChanges())
              handle.current.setEdges(() => updateEdges())
            })
          }
          break
      }
      look(op)
    }
    return out
  } finally {
    flushSync(() => root.unmount())
    host.remove()
    port = undefined
    answer = undefined
  }
}
