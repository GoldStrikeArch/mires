// The rendering core of React Flow: the stores, node adoption, connection lookup, visibility,
// edge geometry, change sets, and the viewport, node, handle and edge components. Everything that
// computes comes from @xyflow/system; the React layer below follows @xyflow/react file by file
// without the pointer, keyboard, measuring and panel features (see CONTRACT.md).
import { React, ReactDOM, ReactDOMClient, JsxRuntime } from '../../node_modules/react-dom/matrix-entry.mjs'
import {
  EdgeChangeset, NodeChangeset, adoptUserNodes, getBezierPath, getEdgePosition, getElevatedEdgeZIndex,
  getNodeDimensions, getNodesInside, getSelectionChanges, infiniteExtent, isEdgeVisible, nodeHasDimensions,
  updateConnectionLookup,
} from '../../node_modules/@xyflow/system/matrix-entry.mjs'

const { createContext, memo, useCallback, useContext, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } = React
const { Fragment, jsx, jsxs } = JsxRuntime

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0
const hashString = (h, s) => {
  for (let i = 0; i < s.length; i++) h = mix(h, s.charCodeAt(i))
  return h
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
const publish = (listeners, ids) => {
  for (const id of ids) {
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

// store/index.ts
const createStores = ({ transform, width, height }) => {
  const viewportStore = createStore({ transform, width, height })
  const nodesStore = createStore({ nodes: [], nodeLookup: new Map(), parentLookup: new Map(), nodesInitialized: false })
  const edgesStore = createStore({ edges: [], edgeLookup: new Map(), connectionLookup: new Map() })
  const connectionStore = createStore({ fromHandle: null, toHandle: null, inProgress: false })
  const pubSub = { nodes: new Map(), edges: new Map(), handles: new Map() }
  const emitNodeChanges = (changes) => {
    if (changes.length > 0) optionsStore.getState().onNodesChange?.(new NodeChangeset(changes))
  }
  const emitEdgeChanges = (changes) => {
    if (changes.length > 0) optionsStore.getState().onEdgesChange?.(new EdgeChangeset(changes))
  }
  const optionsStore = createStore({
    rfId: '1', noPanClassName: 'nopan', nodesDraggable: true, nodesConnectable: true, elementsSelectable: true,
    nodesFocusable: true, edgesFocusable: true, connectionMode: 'strict', onNodesChange: undefined, onEdgesChange: undefined,
    setNodes: (nodes) => {
      const { nodeLookup, parentLookup } = nodesStore.getState()
      const { nodesInitialized, updatedNodes } = adoptUserNodes(nodes, nodeLookup, parentLookup, {
        nodeOrigin: [0, 0], nodeExtent: infiniteExtent, elevateNodesOnSelect: true, checkEquality: true, zIndexMode: 'basic',
      })
      nodesStore.setState({ nodes, nodesInitialized })
      publish(pubSub.nodes, updatedNodes)
    },
    setEdges: (edges) => {
      const { connectionLookup, edgeLookup } = edgesStore.getState()
      const { updatedEdges } = updateConnectionLookup(connectionLookup, edgeLookup, edges)
      edgesStore.setState({ edges })
      publish(pubSub.edges, updatedEdges)
    },
    updateNodePositions: (dragItems, dragging) => {
      const changes = []
      for (const [id, item] of dragItems) changes.push({ id, type: 'position', position: item.position, dragging })
      emitNodeChanges(changes)
    },
    addSelectedNodes: (ids) => {
      emitNodeChanges(getSelectionChanges(nodesStore.getState().nodeLookup, new Set(ids)))
      emitEdgeChanges(getSelectionChanges(edgesStore.getState().edgeLookup))
    },
    addSelectedEdges: (ids) => {
      emitEdgeChanges(getSelectionChanges(edgesStore.getState().edgeLookup, new Set(ids)))
      emitNodeChanges(getSelectionChanges(nodesStore.getState().nodeLookup, new Set()))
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

const useVisibleNodeIds = (onlyVisible) => {
  const { viewportStore, nodesStore } = useStores()
  const viewport = useStore(viewportStore, (s) => (onlyVisible ? s : undefined))
  return useStore(nodesStore, useShallowIds((s) => (onlyVisible
    ? getNodesInside(s.nodeLookup, { x: 0, y: 0, width: viewport.width, height: viewport.height }, viewport.transform, true).map((node) => node.id)
    : Array.from(s.nodeLookup.keys()))))
}
const useVisibleEdgeIds = (onlyVisible) => {
  const { viewportStore, nodesStore, edgesStore } = useStores()
  const viewport = useStore(viewportStore, (s) => (onlyVisible ? s : undefined))
  const nodes = useStore(nodesStore, (s) => (onlyVisible ? s : undefined))
  return useStore(edgesStore, useShallowIds((s) => {
    if (!onlyVisible) return s.edges.map((edge) => edge.id)
    const ids = []
    for (const edge of s.edges) {
      const sourceNode = nodes.nodeLookup.get(edge.source)
      const targetNode = nodes.nodeLookup.get(edge.target)
      if (sourceNode && targetNode && isEdgeVisible({ sourceNode, targetNode, width: viewport.width, height: viewport.height, transform: viewport.transform })) {
        ids.push(edge.id)
      }
    }
    return ids
  }))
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
  const dimensions = getNodeDimensions(node)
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
      visibility: nodeHasDimensions(node) ? 'visible' : 'hidden',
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
  const [path] = getBezierPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition })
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
    const position = getEdgePosition({ id, sourceNode, targetNode, sourceHandle: null, targetHandle: null, connectionMode })
    const zIndex = getElevatedEdgeZIndex({ selected: edge.selected, zIndex: edge.zIndex, sourceNode, targetNode, elevateOnSelect: true, zIndexMode: 'basic' })
    return position && { ...position, zIndex }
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

// The application: controlled nodes and edges, as in the React Flow documentation.
const App = ({ initialNodes, initialEdges, handle, stores, onlyRenderVisibleElements }) => {
  const [nodes, setNodes] = useState(initialNodes)
  const [edges, setEdges] = useState(initialEdges)
  const onNodesChange = useCallback((changes) => setNodes((current) => changes.applyTo(current)), [])
  const onEdgesChange = useCallback((changes) => setEdges((current) => changes.applyTo(current)), [])
  handle.current = { nodes, edges, setNodes, setEdges }
  return jsx(ReactFlow, { stores, nodes, edges, onNodesChange, onEdgesChange, onlyRenderVisibleElements })
}

export function run(input) {
  const random = mulberry32(input.seed)
  const int = (n) => Math.floor(random() * n)
  const content = mulberry32(input.seed + input.salt)
  const jitter = (n) => Math.floor(content() * n)
  const columns = Math.ceil(Math.sqrt(input.nodes))
  const makeNode = (i) => {
    const width = 100 + jitter(80)
    const height = 36 + jitter(20)
    return {
      id: `n${i}`,
      position: { x: (i % columns) * 220 + jitter(40), y: Math.floor(i / columns) * 130 + jitter(40) },
      data: { label: `Node ${i}` },
      width,
      height,
      handles: [
        { type: 'target', position: 'top', x: width / 2 - 3, y: -3, width: 6, height: 6 },
        { type: 'source', position: 'bottom', x: width / 2 - 3, y: height - 3, width: 6, height: 6 },
      ],
    }
  }
  const makeEdge = (i, source, target) => ({ id: `e${i}`, source, target })
  const initialNodes = Array.from({ length: input.nodes }, (_, i) => makeNode(i))
  const initialEdges = []
  for (let i = 1; i < input.nodes; i++) {
    initialEdges.push(makeEdge(initialEdges.length, `n${Math.max(0, i - 1 - int(columns + 1))}`, `n${i}`))
    if (int(100) < input.extraEdges) initialEdges.push(makeEdge(initialEdges.length, `n${int(i)}`, `n${i}`))
  }
  let nodeCount = initialNodes.length
  let edgeCount = initialEdges.length

  const stores = createStores({ transform: [0, 0, 1], width: input.width, height: input.height })
  const { optionsStore, viewportStore, nodesStore, edgesStore } = stores
  const handle = { current: null }
  const host = document.createElement('div')
  document.body.appendChild(host)
  const root = ReactDOMClient.createRoot(host)
  const flush = (work) => ReactDOM.flushSync(work)
  const click = (element) => flush(() => element.dispatchEvent(new MouseEvent('click', { bubbles: true })))
  const out = []
  try {
    flush(() => root.render(jsx(App, { initialNodes, initialEdges, handle, stores, onlyRenderVisibleElements: input.visibleOnly })))
    const viewport = host.querySelector('.react-flow__viewport')
    const [edgeLayer, nodeLayer] = viewport.children
    let hash = 0
    const look = (op) => {
      const nodeTotal = nodeLayer.childElementCount
      const edgeTotal = edgeLayer.childElementCount
      if (nodeTotal > 0) hash = hashString(hash, nodeLayer.children[int(nodeTotal)].style.transform)
      if (edgeTotal > 0) hash = hashString(hash, edgeLayer.children[int(edgeTotal)].querySelector('path').getAttribute('d'))
      const { nodes, nodeLookup } = nodesStore.getState()
      out.push([op, nodes.length, nodeLookup.size, edgesStore.getState().edges.length, edgesStore.getState().connectionLookup.size,
        nodeTotal, edgeTotal, viewport.style.transform, hash])
      if (input.detail) out.push(host.innerHTML)
    }
    look('mount')
    for (let step = 0; step < input.steps; step++) {
      const op = input.script[step % input.script.length]
      switch (op) {
        case 'drag': {
          // The selected nodes, or a random visible one, follow the pointer.
          const { nodeLookup } = nodesStore.getState()
          const items = new Map()
          for (const node of nodeLookup.values()) if (node.selected) items.set(node.id, { position: node.position })
          if (items.size === 0 && nodeLayer.childElementCount > 0) {
            const id = nodeLayer.children[int(nodeLayer.childElementCount)].getAttribute('data-id')
            items.set(id, { position: nodeLookup.get(id).position })
          }
          for (let tick = input.ticks; tick >= 0; tick--) {
            const dx = int(21) - 8
            const dy = int(17) - 6
            for (const [id, { position }] of items) items.set(id, { position: { x: position.x + dx, y: position.y + dy } })
            flush(() => optionsStore.getState().updateNodePositions(items, tick > 0))
          }
          break
        }
        case 'select':
          if (nodeLayer.childElementCount > 0) click(nodeLayer.children[int(nodeLayer.childElementCount)])
          break
        case 'edge':
          if (edgeLayer.childElementCount > 0) click(edgeLayer.children[int(edgeLayer.childElementCount)].querySelector('.react-flow__edge-interaction'))
          break
        case 'pan':
          for (let tick = 0; tick < input.ticks; tick++) {
            const { transform } = viewportStore.getState()
            const next = [transform[0] - int(60) + 20, transform[1] - int(40) + 12, transform[2]]
            flush(() => viewportStore.setState({ transform: next }))
          }
          break
        case 'zoom': {
          const zoom = [0.5, 0.75, 1, 1.25][int(4)]
          const span = columns * 130 * zoom
          flush(() => viewportStore.setState({ transform: [-int(span), -int(span), zoom] }))
          break
        }
        case 'label': {
          const changes = []
          const { nodes } = handle.current
          for (let i = 0; i < 5 && nodes.length > 0; i++) {
            const { id } = nodes[int(nodes.length)]
            changes.push({ id, type: 'data', data: { label: `Renamed ${id} ${jitter(1000)}` } })
          }
          flush(() => handle.current.setNodes((current) => new NodeChangeset(changes).applyTo(current)))
          break
        }
        case 'add': {
          const { nodes } = handle.current
          const added = []
          const edges = []
          for (let i = 0; i < 5; i++) {
            const node = makeNode(nodeCount++)
            const source = nodes.length > 0 ? nodes[int(nodes.length)].id : node.id
            added.push({ id: node.id, type: 'add', item: node })
            edges.push(makeEdge(edgeCount++, source, node.id))
          }
          flush(() => {
            handle.current.setNodes((current) => new NodeChangeset(added).applyTo(current))
            handle.current.setEdges((current) => current.concat(edges))
          })
          break
        }
        case 'remove': {
          const { nodes } = handle.current
          if (nodes.length > 1) {
            const { id } = nodes[int(nodes.length)]
            flush(() => {
              handle.current.setNodes((current) => new NodeChangeset([{ id, type: 'remove' }]).applyTo(current))
              handle.current.setEdges((current) => current.filter((edge) => edge.source !== id && edge.target !== id))
            })
          }
          break
        }
      }
      look(op)
    }
    return out
  } finally {
    flush(() => root.unmount())
    host.remove()
  }
}
