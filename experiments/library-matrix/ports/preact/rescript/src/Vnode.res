// create-element.js and the types of internal.d.ts.
open Witness

@unboxed type key = Id(int) | Name(string)

@unboxed
type value =
  | @as(null) Null
  | String(string)
  | Int(int)
  | Bool(bool)
  | Style(dict<null<string>>)
  | Handler(Host.handler)

type cleanup = unit => unit

type nodeRef =
  | Object(ref<option<Host.node>>)
  | Callback(option<Host.node> => option<cleanup>)

// What a callback ref left on its element; the slot is cleared when the ref is detached.
type attachment = Plain | WithCleanup(cleanup)
@get external attachment: Host.node => nullable<attachment> = "_refCleanup"
@set external setAttachment: (Host.node, nullable<attachment>) => unit = "_refCleanup"

@unboxed type dep = DepInt(int) | DepString(string) | DepBool(bool)

@unboxed
type rec child =
  | @as(null) Empty
  | Text(string)
  | Node(vnode)
  | List(array<child>)

and kind =
  | TextNode(string)
  | Element({tag: string, props: dict<value>, content: child})
  | Fragment(child)
  | Component({component: componentType, props: univ})

and vnode = {
  mutable kind: kind,
  key: option<key>,
  ref: option<nodeRef>,
  mutable children: option<array<option<vnode>>>,
  mutable parent: option<vnode>,
  mutable depth: int,
  mutable dom: option<Host.node>,
  mutable component: option<component>,
  mutable original: int,
  mutable index: int,
  mutable flags: int,
}

// What a component's constructor and prototype hold. Function components only have `render`.
and componentType = {
  isClass: bool,
  initialState: univ => univ,
  render: component => child,
  isUpdateNeeded: option<(component, univ, univ) => bool>,
  didMount: option<component => unit>,
  didUpdate: option<(component, univ, univ) => unit>,
  onUnmount: option<component => unit>,
  stateFromError: option<(univ, exn) => univ>,
  didCatch: option<(component, exn) => unit>,
}

and component = {
  componentType: componentType,
  mutable props: univ,
  mutable context: dict<component>,
  mutable globalContext: option<dict<component>>,
  mutable state: univ,
  mutable nextState: univ,
  mutable vnode: option<vnode>,
  mutable parentDom: option<Host.node>,
  mutable bits: int,
  mutable renderCallbacks: array<renderCallback>,
  mutable stateCallbacks: array<unit => unit>,
  mutable hooks: option<hooks>,
  // Instance members that contexts and hooks install or wrap.
  mutable shouldUpdate: option<(component, univ, univ) => bool>,
  mutable willUnmount: option<component => unit>,
  mutable childContext: option<dict<component>>,
  mutable subscribe: option<component => unit>,
}

and renderCallback =
  | Call(unit => unit)
  | LayoutEffect(effect)

and hooks = {list: array<hook>, mutable pendingEffects: array<effect>}

and hook =
  | Reducer(reducer)
  | Effect(effect)
  | Memo({cell: univ})
  | Context({mutable subscribed: bool})

// `cell` is the typed state of the hook, the functions are the renderer's view of it.
and reducer = {
  cell: univ,
  applyNext: unit => unit,
  pending: unit => pending,
}

and pending = NoUpdate | SameValue | NewValue

and effect = {
  mutable phase: phase,
  mutable run: unit => option<cleanup>,
  mutable cleanup: option<cleanup>,
  mutable args: option<array<dep>>,
  mutable pendingArgs: option<array<dep>>,
}

// An unmounted component's passive cleanup reports its errors to a surviving component.
and phase = Layout | Passive | Unmounted(option<component>)

// vnode.flags
let insertVnode = 4
let matched = 2
let lisCandidate = 16

// component.bits
let processingException = 1
let pendingError = 2
let force = 4
let dirty = 8

let has = (bits, flag) => (bits &&& flag) !== 0

type options = {
  mutable vnode: option<vnode => unit>,
  mutable root: option<(child, Host.node) => unit>,
  mutable diff: option<vnode => unit>,
  mutable render: option<vnode => unit>,
  mutable diffed: option<vnode => unit>,
  mutable commit: option<(vnode, array<component>) => unit>,
  mutable unmount: option<vnode => unit>,
  mutable flushEffects: option<unit => unit>,
  mutable event: option<Host.event => Host.event>,
  mutable catchError: (exn, option<vnode>) => unit,
  mutable debounceRendering: (unit => unit) => unit,
  mutable requestAnimationFrame: (unit => unit) => unit,
}

let options = {
  vnode: None,
  root: None,
  diff: None,
  render: None,
  diffed: None,
  commit: None,
  unmount: None,
  flushEffects: None,
  event: None,
  catchError: (error, _) => throw(error),
  debounceRendering: flush => flush(),
  requestAnimationFrame: flush => flush(),
}

let vnodeId = ref(0)

let createVnode = (kind, ~key=?, ~ref=?, ~original=0) => {
  if original === 0 {
    vnodeId := vnodeId.contents + 1
  }
  let vnode = {
    kind,
    key,
    ref,
    children: None,
    parent: None,
    depth: 0,
    dom: None,
    component: None,
    original: original === 0 ? vnodeId.contents : original,
    index: -1,
    flags: 0,
  }
  switch options.vnode {
  | Some(hook) if original === 0 => hook(vnode)
  | _ => ()
  }
  vnode
}

// The vnode keeps its own dictionary, as in Preact: the caller may reuse or change `props`.
let element = (tag, ~key=?, ~ref=?, props, content) =>
  Node(createVnode(Element({tag, props: Dict.copy(props), content}), ~key?, ~ref?))

let fragment = (~key=?, content) => Node(createVnode(Fragment(List(content)), ~key?))
