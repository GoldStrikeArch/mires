// component.js and diff/catch-error.js: components, state updates and the render queue.
open Vnode

let rerenderQueue: array<component> = []
let rerenderCount = ref(0)
let prevDebounce = ref(None)

let depth = (component: component) => component.vnode->Option.mapOr(0, vnode => vnode.depth)

let rec enqueueRender = component => {
  let isFirst = if component.bits->has(dirty) {
    false
  } else {
    component.bits = component.bits ||| dirty
    rerenderQueue->Array.push(component)
    rerenderCount := rerenderCount.contents + 1
    rerenderCount.contents === 1
  }
  if isFirst || prevDebounce.contents !== Some(options.debounceRendering) {
    prevDebounce := Some(options.debounceRendering)
    options.debounceRendering(process)
  }
}

// Flushes the queue in the order of depth, then of insertion.
and process = () => {
  let length = ref(1)
  let flush = () =>
    while rerenderQueue->Array.length > 0 {
      options.flushEffects->Option.forEach(hook => hook())
      if rerenderQueue->Array.length > length.contents {
        rerenderQueue->Array.sort((a, b) => Int.compare(depth(a), depth(b)))
      }
      let next = rerenderQueue->Array.shift
      length := rerenderQueue->Array.length
      switch next {
      | Some({vnode: Some(oldVnode), parentDom: Some(parentDom)} as component) if component.bits->has(dirty) =>
        renderComponent(component, oldVnode, parentDom)
      | _ => ()
      }
    }
  let reschedule = () => {
    rerenderCount := rerenderQueue->Array.length
    if rerenderCount.contents > 0 {
      options.debounceRendering(process)
    }
  }
  switch flush() {
  | () => reschedule()
  | exception error =>
    reschedule()
    throw(error)
  }
}

and renderComponent = (component, oldVnode, parentDom) => {
  let oldDom = oldVnode.dom
  let commitQueue = []
  let refQueue = []
  let newVnode = {...oldVnode, original: oldVnode.original + 1}
  options.vnode->Option.forEach(hook => hook(newVnode))
  Diff.diff(
    parentDom,
    newVnode,
    Some(oldVnode),
    component.globalContext->Option.getOr(component.context),
    parentDom->Host.namespaceURI->Null.getOr(""),
    commitQueue,
    oldDom === None ? Diff.getDomSibling(oldVnode) : oldDom,
    refQueue,
  )->ignore
  newVnode.original = oldVnode.original
  switch newVnode.parent {
  | Some({children: Some(siblings)}) => siblings->Array.setUnsafe(newVnode.index, Some(newVnode))
  | _ => ()
  }
  Diff.commitRoot(commitQueue, newVnode, refQueue)
  oldVnode.parent = None
  oldVnode.dom = None

  if newVnode.dom !== oldDom {
    updateParentDom(newVnode)
  }
}

// The first DOM node of a component is also that of the components around it.
and updateParentDom = vnode =>
  switch vnode.parent {
  | Some({component: Some(_)} as parent) =>
    parent.dom = Diff.getChildren(parent)->Array.findMap(child => child->Option.flatMap(child => child.dom))
    updateParentDom(parent)
  | _ => ()
  }

let setState = (component: component, update: Witness.univ => Witness.univ, ~callback=?) => {
  component.nextState = update(component.nextState)
  if component.vnode !== None {
    callback->Option.forEach(callback => component.stateCallbacks->Array.push(callback))
    enqueueRender(component)
  }
}

let forceUpdate = (component: component, ~callback=?) =>
  if component.vnode !== None {
    component.bits = component.bits ||| force
    callback->Option.forEach(callback => component.renderCallbacks->Array.push(Call(callback)))
    enqueueRender(component)
  }

// Offers the error to a boundary; true when one took it and is going to render again.
let handleError = (component, error) => {
  component.bits = component.bits ||| force
  let {stateFromError, didCatch} = component.componentType
  stateFromError->Option.forEach(stateFromError =>
    component->setState(state => stateFromError(state, error))
  )
  didCatch->Option.forEach(didCatch => didCatch(component, error))
  (stateFromError !== None || didCatch !== None) && component.bits->has(dirty)
}

let rec catchError = (error, parent) =>
  switch parent {
  | None =>
    rerenderCount := 0
    throw(error)
  | Some({component: Some({vnode: Some(vnode)} as component)}) if !(component.bits->has(processingException)) =>
    switch handleError(component, error) {
    | true => component.bits = component.bits ||| pendingError
    | false => catchError(error, vnode.parent)
    | exception error => catchError(error, vnode.parent)
    }
  | Some(vnode) => catchError(error, vnode.parent)
  }

options.catchError = catchError

// Typed definitions. A `class` names the types of a class component, so that its methods can call
// `setState` on `this`.
type class<'props, 'state> = {props: Witness.t<'props>, state: Witness.t<'state>}
let class = () => {props: Witness.make(), state: Witness.make()}

let update = (this, class, update, ~callback=?) =>
  this->setState(state => class.state.inject(update(class.state.project(state))), ~callback?)

let define = (
  {props, state}: class<'props, 'state>,
  ~initialState,
  ~render,
  ~shouldUpdate=?,
  ~didMount=?,
  ~didUpdate=?,
  ~willUnmount=?,
  ~stateFromError=?,
  ~didCatch=?,
) => {
  let component = {
    isClass: true,
    initialState: value => state.inject(initialState(props.project(value))),
    render: this => render(this, props.project(this.props), state.project(this.state)),
    isUpdateNeeded: shouldUpdate->Option.map(shouldUpdate =>
      (this: component, nextProps, nextState) =>
        shouldUpdate(
          (props.project(this.props), state.project(this.state)),
          (props.project(nextProps), state.project(nextState)),
        )
    ),
    didMount,
    didUpdate: didUpdate->Option.map(didUpdate =>
      (this: component, oldProps, oldState) =>
        didUpdate(
          (props.project(oldProps), state.project(oldState)),
          (props.project(this.props), state.project(this.state)),
        )
    ),
    onUnmount: willUnmount,
    stateFromError: stateFromError->Option.map(stateFromError =>
      (value, error) => state.inject(stateFromError(state.project(value), error))
    ),
    didCatch,
  }
  (~key=?, value) => Node(createVnode(Component({component, props: props.inject(value)}), ~key?))
}

let noState = Witness.make()

// A function component; `render` gets the component itself, for trees that nest it.
let recursive = render => {
  let props = Witness.make()
  let rec component = {
    isClass: false,
    initialState: _ => noState.inject(),
    render: (this: component) => render(make, props.project(this.props)),
    isUpdateNeeded: None,
    didMount: None,
    didUpdate: None,
    onUnmount: None,
    stateFromError: None,
    didCatch: None,
  }
  and make = (~key=?, value) => Node(createVnode(Component({component, props: props.inject(value)}), ~key?))
  make
}

let functional = render => recursive((_, props) => render(props))
