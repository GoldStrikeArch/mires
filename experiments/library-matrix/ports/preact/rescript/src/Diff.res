// diff/index.js and diff/children.js, plus getDomSibling, which they share with the render queue.
open Vnode

type refUpdate = {ref: nodeRef, node: option<Host.node>, owner: vnode}

let isElement = vnode =>
  switch vnode.kind {
  | Element(_) | TextNode(_) => true
  | Fragment(_) | Component(_) => false
  }

let isText = vnode =>
  switch vnode.kind {
  | TextNode(_) => true
  | _ => false
  }

let fragmentType = {
  isClass: false,
  initialState: props => props,
  render: _ => Empty,
  isUpdateNeeded: None,
  didMount: None,
  didUpdate: None,
  onUnmount: None,
  stateFromError: None,
  didCatch: None,
}

let noProps = Witness.make().inject()
let noAttributes: dict<value> = Dict.make()

let ownerDocument = dom => dom->Host.ownerDocument->Null.getOr(Host.document)

let getChildren = vnode => vnode.children->Option.getOr([])

let rec firstDomFrom = (vnode, childIndex) => {
  let children = getChildren(vnode)
  let index = ref(childIndex)
  let found = ref(None)
  while found.contents === None && index.contents < children->Array.length {
    switch children->Array.getUnsafe(index.contents) {
    | Some({dom: Some(_) as dom}) => found := dom
    | _ => index := index.contents + 1
    }
  }
  switch found.contents {
  | Some(_) as dom => dom
  | None => isElement(vnode) ? None : getDomSibling(vnode)
  }
}

and getDomSibling = vnode =>
  switch vnode.parent {
  | Some(parent) => firstDomFrom(parent, vnode.index + 1)
  | None => None
  }

let removeNode = dom =>
  switch dom {
  | Some(node) if node->Host.parentNode !== None => node->Host.remove
  | _ => ()
  }

let applyRef = (nodeRef, node, vnode: vnode, ~owner: option<vnode>=?) =>
  try {
    switch (nodeRef, node) {
    | (Object(cell), _) => cell := node
    | (Callback(attach), Some(element)) =>
      element->setAttachment(
        switch attach(node) {
        | Some(cleanup) => Value(WithCleanup(cleanup))
        | None => Value(Plain)
        },
      )
    | (Callback(attach), None) =>
      switch owner {
      | Some({dom: Some(element)}) =>
        let attachment = element->attachment
        element->setAttachment(Null)
        switch attachment {
        | Null | Undefined => ()
        | Value(WithCleanup(cleanup)) => cleanup()
        | Value(Plain) => attach(None)->ignore
        }
      | _ => ()
      }
    }
  } catch {
  | error => options.catchError(error, vnode.parent)
  }

let rec unmount = (vnode, parentVnode: vnode, ~skipRemove=false) => {
  switch options.unmount {
  | Some(hook) => hook(vnode)
  | None => ()
  }
  switch vnode.ref {
  | Some(Object({contents: Some(_) as node})) if node !== vnode.dom => ()
  | Some(nodeRef) => applyRef(nodeRef, None, parentVnode, ~owner=vnode)
  | None => ()
  }
  switch vnode.component {
  | Some(component) =>
    switch component.willUnmount {
    | Some(willUnmount) =>
      try willUnmount(component) catch {
      | error => options.catchError(error, parentVnode.parent)
      }
    | None => ()
    }
    component.parentDom = None
    component.globalContext = None
  | None => ()
  }
  let skipChildren = isElement(vnode) || skipRemove
  switch vnode.children {
  | Some(children) =>
    for i in 0 to children->Array.length - 1 {
      switch children->Array.getUnsafe(i) {
      | Some(child) => unmount(child, parentVnode, ~skipRemove=skipChildren)
      | None => ()
      }
    }
  | None => ()
  }
  if !skipRemove {
    removeNode(vnode.dom)
  }
  vnode.dom = None
  vnode.component = None
  vnode.parent = None
}

let sameType = (a, b) =>
  switch (a.kind, b.kind) {
  | (Element({tag: a}), Element({tag: b})) => a === b
  | (Component({component: a}), Component({component: b})) => a === b
  | (TextNode(_), TextNode(_)) | (Fragment(_), Fragment(_)) => true
  | _ => false
  }

let isMatch = (old, childVnode) =>
  switch old {
  | Some(old) => !(old.flags->has(matched)) && childVnode.key === old.key && sameType(childVnode, old)
  | None => false
  }

let findMatchingIndex = (childVnode, oldChildren, skewedIndex, remainingOldChildren) => {
  let length = oldChildren->Array.length
  let inRange = skewedIndex >= 0 && skewedIndex < length
  let candidate = inRange ? oldChildren->Array.getUnsafe(skewedIndex) : None
  let isFree = switch candidate {
  | Some(old) => !(old.flags->has(matched))
  | None => false
  }
  if (inRange && candidate === None && childVnode.key === None) || isMatch(candidate, childVnode) {
    skewedIndex
  } else if remainingOldChildren > (isFree ? 1 : 0) {
    let x = ref(skewedIndex - 1)
    while x.contents >= 0 && !(x.contents < length && isMatch(oldChildren->Array.getUnsafe(x.contents), childVnode)) {
      x := x.contents - 1
    }
    if x.contents < 0 {
      x := max(skewedIndex + 1, 0)
      while x.contents < length && !isMatch(oldChildren->Array.getUnsafe(x.contents), childVnode) {
        x := x.contents + 1
      }
    }
    x.contents < length ? x.contents : -1
  } else {
    -1
  }
}

// Marks every matched child outside the longest increasing subsequence of old indices.
let markMoves = newChildren => {
  let tails = []
  let lisLengths = Array.make(~length=newChildren->Array.length, 0)
  newChildren->Array.forEachWithIndex((child, i) =>
    switch child {
    | Some(child) if child.flags->has(lisCandidate) =>
      let low = ref(0)
      let high = ref(tails->Array.length)
      while low.contents < high.contents {
        let mid = (low.contents + high.contents) / 2
        if tails->Array.getUnsafe(mid) < child.index {
          low := mid + 1
        } else {
          high := mid
        }
      }
      tails->Array.setUnsafe(low.contents, child.index)
      lisLengths->Array.setUnsafe(i, low.contents + 1)
    | _ => ()
    }
  )
  let remaining = ref(tails->Array.length)
  for i in newChildren->Array.length - 1 downto 0 {
    switch (newChildren->Array.getUnsafe(i), lisLengths->Array.getUnsafe(i)) {
    | (Some(_), length) if length === remaining.contents && length > 0 => remaining := remaining.contents - 1
    | (Some(child), length) if length > 0 => child.flags = child.flags ||| insertVnode
    | _ => ()
    }
  }
}

let toVnode = child =>
  switch child {
  | Empty => None
  | Text(text) => Some(createVnode(TextNode(text)))
  | List(content) => Some(createVnode(Fragment(List(content))))
  // A vnode that is already in use gets a copy with its own DOM and component.
  | Node(vnode) if vnode.depth > 0 =>
    Some(createVnode(vnode.kind, ~key=?vnode.key, ~ref=?vnode.ref, ~original=vnode.original))
  | Node(vnode) => Some(vnode)
  }

let constructNewChildren = (newParentVnode, renderResult, oldChildren, oldDom) => {
  let newLength = renderResult->Array.length
  let oldLength = oldChildren->Array.length
  let remainingOldChildren = ref(oldLength)
  let skew = ref(0)
  let moved = ref(false)

  let newChildren = renderResult->Array.mapWithIndex((child, i) => {
    let child = toVnode(child)
    switch child {
    | None => ()
    | Some(childVnode) =>
      let skewedIndex = i + skew.contents
      childVnode.parent = Some(newParentVnode)
      childVnode.depth = newParentVnode.depth + 1
      let matchingIndex = findMatchingIndex(childVnode, oldChildren, skewedIndex, remainingOldChildren.contents)
      // Holds the index of the matching old child until diffChildren has read it.
      childVnode.index = matchingIndex
      let oldVnode = if matchingIndex !== -1 {
        remainingOldChildren := remainingOldChildren.contents - 1
        oldChildren->Array.getUnsafe(matchingIndex)
      } else {
        None
      }
      switch oldVnode {
      | Some(old) => old.flags = old.flags ||| matched
      | None => ()
      }
      switch oldVnode {
      | Some(old) if old.original !== 0 =>
        childVnode.flags = childVnode.flags ||| lisCandidate
        if matchingIndex === skewedIndex - 1 {
          skew := skew.contents - 1
        } else if matchingIndex === skewedIndex + 1 {
          skew := skew.contents + 1
        } else if matchingIndex !== skewedIndex {
          skew := skew.contents + (matchingIndex > skewedIndex ? -1 : 1)
          moved := true
        }
      | _ =>
        if matchingIndex === -1 {
          if newLength > oldLength {
            skew := skew.contents - 1
          } else if newLength < oldLength {
            skew := skew.contents + 1
          }
        }
        if isElement(childVnode) {
          childVnode.flags = childVnode.flags ||| insertVnode
        }
      }
    }
    child
  })
  newParentVnode.children = Some(newChildren)

  if moved.contents {
    markMoves(newChildren)
  }

  let oldDom = ref(oldDom)
  if remainingOldChildren.contents > 0 {
    for i in 0 to oldLength - 1 {
      switch oldChildren->Array.getUnsafe(i) {
      | Some(old) if !(old.flags->has(matched)) =>
        if old.dom === oldDom.contents {
          oldDom := getDomSibling(old)
        }
        unmount(old, old)
      | _ => ()
      }
    }
  }
  oldDom.contents
}

let rec skipComments = node =>
  switch node {
  | Some(comment) if comment->Host.nodeType === 8 => skipComments(comment->Host.nextSibling)
  | _ => node
  }

let rec skipOwnComments = node =>
  switch node {
  | Some(comment) if comment->Host.nodeType === 8 && !(comment->Host.commentData->String.startsWith("$s")) =>
    skipOwnComments(comment->Host.nextSibling)
  | _ => node
  }

let isDetached = node =>
  switch node {
  | Some(node) => node->Host.parentNode === None
  | None => false
  }

let rec insert = (vnode, oldDom, parentDom, isMounting) =>
  if isElement(vnode) {
    let oldDom = if isDetached(oldDom) {
      let sibling = getDomSibling(vnode)
      isDetached(sibling) ? None : sibling
    } else {
      oldDom
    }
    if vnode.dom !== skipComments(oldDom) {
      let dom = vnode.dom->Option.getUnsafe
      let before = oldDom->Null.fromOption
      let canMove = switch parentDom->Host.moveBefore {
      | Value(_) => true
      | Null | Undefined => false
      }
      if !isMounting && canMove && dom->Host.parentNode !== None {
        parentDom->Host.callMoveBefore(dom, before)
      } else {
        parentDom->Host.insertBefore(dom, before)
      }
    }
    skipOwnComments(vnode.dom->Option.flatMap(dom => dom->Host.nextSibling))
  } else {
    let oldDom = ref(oldDom)
    switch vnode.children {
    | Some(children) =>
      for i in 0 to children->Array.length - 1 {
        switch children->Array.getUnsafe(i) {
        | Some(child) =>
          child.parent = Some(vnode)
          oldDom := insert(child, oldDom.contents, parentDom, false)
        | None => ()
        }
      }
    | None => ()
    }
    oldDom.contents
  }

let adoptChildren = vnode =>
  getChildren(vnode)->Array.forEach(child =>
    switch child {
    | Some(child) => child.parent = Some(vnode)
    | None => ()
    }
  )

let rec markAsForce = vnode => {
  switch vnode.component {
  | Some(component) => component.bits = component.bits ||| force
  | None => ()
  }
  getChildren(vnode)->Array.forEach(child => child->Option.forEach(markAsForce))
}

let flushStateCallbacks = component => {
  component.stateCallbacks->Array.forEach(callback => component.renderCallbacks->Array.push(Call(callback)))
  component.stateCallbacks = []
}

let instantiate = (componentType, props, globalContext) => {
  let state = componentType.initialState(props)
  {
    componentType,
    props,
    context: globalContext,
    globalContext: Some(globalContext),
    state,
    nextState: state,
    vnode: None,
    parentDom: None,
    bits: dirty,
    renderCallbacks: [],
    stateCallbacks: [],
    hooks: None,
    shouldUpdate: componentType.isUpdateNeeded,
    willUnmount: componentType.onUnmount,
    childContext: None,
    subscribe: None,
  }
}

let rec diffChildren = (
  parentDom,
  renderResult,
  newParentVnode,
  oldParentVnode: option<vnode>,
  globalContext,
  namespace,
  commitQueue,
  oldDom,
  refQueue,
) => {
  let oldChildren = oldParentVnode->Option.mapOr([], getChildren)
  let renderResult = switch renderResult {
  | List(children) => children
  | child => [child]
  }
  let oldDom = ref(constructNewChildren(newParentVnode, renderResult, oldChildren, oldDom))
  let firstChildDom = ref(None)

  getChildren(newParentVnode)->Array.forEachWithIndex((child, i) =>
    switch child {
    | None => ()
    | Some(childVnode) =>
      let oldVnode = childVnode.index === -1 ? None : oldChildren->Array.getUnsafe(childVnode.index)
      childVnode.index = i
      let result = diff(parentDom, childVnode, oldVnode, globalContext, namespace, commitQueue, oldDom.contents, refQueue)
      let newDom = childVnode.dom
      let oldRef = oldVnode->Option.flatMap(old => old.ref)
      if oldRef !== childVnode.ref {
        switch oldRef {
        | Some(old) => applyRef(old, None, childVnode, ~owner=?oldVnode)
        | None => ()
        }
        switch childVnode.ref {
        | Some(ref) => refQueue->Array.push({ref, node: newDom, owner: childVnode})
        | None => ()
        }
      }
      if firstChildDom.contents === None {
        firstChildDom := newDom
      }

      let isPlaced =
        childVnode.original !== 0 &&
        oldDom.contents !== None &&
        oldDom.contents === oldVnode->Option.flatMap(old => old.dom) &&
        !isElement(childVnode)
      if childVnode.flags->has(insertVnode) && !isPlaced {
        let isMounting = oldVnode->Option.mapOr(true, old => old.original === 0)
        oldDom := insert(childVnode, oldDom.contents, parentDom, isMounting)
      } else if !isElement(childVnode) {
        oldDom := result
      } else {
        switch newDom {
        | Some(dom) => oldDom := dom->Host.nextSibling
        | None => ()
        }
      }

      // The old vnode's DOM is stale from here on, hide it from getDomSibling.
      switch oldVnode {
      | Some({parent: Some(_)} as old) =>
        old.parent = None
        old.dom = None
      | _ => ()
      }
      childVnode.flags = childVnode.flags &&& ~~~(insertVnode ||| lisCandidate)
    }
  )

  newParentVnode.dom = firstChildDom.contents
  oldDom.contents
}

and diff = (parentDom, newVnode, oldVnode, globalContext, namespace, commitQueue, oldDom, refQueue) => {
  switch options.diff {
  | Some(hook) => hook(newVnode)
  | None => ()
  }
  let nextDom = switch newVnode.kind {
  | TextNode(text) =>
    newVnode.dom = Some(diffText(oldVnode, text, parentDom))
    newVnode.dom
  | Element({tag, props, content}) =>
    newVnode.dom = Some(
      diffElement(newVnode, oldVnode, tag, props, content, globalContext, namespace, commitQueue, refQueue, parentDom),
    )
    newVnode.dom
  | Fragment(_) | Component(_) =>
    let committed = commitQueue->Array.length
    try diffComponent(
      parentDom,
      newVnode,
      oldVnode,
      globalContext,
      namespace,
      commitQueue,
      oldDom,
      refQueue,
    ) catch {
    | error =>
      commitQueue->Array.splice(~start=committed, ~remove=commitQueue->Array.length - committed, ~insert=[])
      newVnode.original = 0
      newVnode.dom = oldVnode->Option.flatMap(old => old.dom)
      if newVnode.children === None {
        newVnode.children = Some(oldVnode->Option.mapOr([], getChildren))
      }
      adoptChildren(newVnode)
      markAsForce(newVnode)
      switch oldVnode {
      | Some({component: Some(component)}) if component.vnode !== Some(newVnode) =>
        newVnode.component = Some(component)
        component.vnode = Some(newVnode)
      | _ => ()
      }
      options.catchError(error, newVnode.parent)
      oldDom
    }
  }
  switch options.diffed {
  | Some(hook) => hook(newVnode)
  | None => ()
  }
  nextDom
}

and diffComponent = (parentDom, newVnode, oldVnode, globalContext, namespace, commitQueue, oldDom, refQueue) => {
  let (componentType, newProps) = switch newVnode.kind {
  | Component({component, props}) => (component, props)
  | _ => (fragmentType, noProps)
  }
  let mounted = oldVnode->Option.flatMap(old => old.component)
  let component = switch mounted {
  | Some(component) =>
    if component.bits->has(pendingError) {
      component.bits = component.bits ||| processingException
    }
    component
  | None => instantiate(componentType, newProps, globalContext)
  }
  newVnode.component = Some(component)
  let oldProps = component.props
  let oldState = component.state
  component.vnode = Some(newVnode)

  let isBailout = switch (mounted, oldVnode) {
  | (Some(_), Some(oldVnode)) =>
    let isSame = newVnode.original === oldVnode.original
    if (
      (isSame && !(component.bits->has(dirty))) ||
        (!(component.bits->has(force)) &&
        component.shouldUpdate->Option.mapOr(false, shouldUpdate =>
          !shouldUpdate(component, newProps, component.nextState)
        ))
    ) {
      if !isSame {
        component.props = newProps
        component.state = component.nextState
        component.bits = component.bits &&& ~~~dirty
      }
      newVnode.dom = oldVnode.dom
      newVnode.children = oldVnode.children
      adoptChildren(newVnode)
      flushStateCallbacks(component)
      if component.renderCallbacks->Array.length > 0 {
        commitQueue->Array.push(component)
      }
      true
    } else {
      componentType.didUpdate->Option.forEach(didUpdate =>
        component.renderCallbacks->Array.push(Call(() => didUpdate(component, oldProps, oldState)))
      )
      false
    }
  | _ =>
    componentType.didMount->Option.forEach(didMount =>
      component.renderCallbacks->Array.push(Call(() => didMount(component)))
    )
    false
  }

  if isBailout {
    oldVnode->Option.flatMap(getDomSibling)
  } else {
    component.context = globalContext
    component.props = newProps
    component.parentDom = Some(parentDom)
    component.bits = component.bits &&& ~~~force

    // Function components run again while they set state during render.
    let rec render = remaining => {
      component.bits = component.bits &&& ~~~dirty
      options.render->Option.forEach(hook => hook(newVnode))
      component.state = component.nextState
      let result = switch newVnode.kind {
      | Fragment(content) => content
      | _ => componentType.render(component)
      }
      component.bits->has(dirty) && remaining > 1 ? render(remaining - 1) : result
    }
    let result = render(componentType.isClass ? 1 : 25)
    if componentType.isClass {
      flushStateCallbacks(component)
    }
    component.state = component.nextState

    let globalContext = switch component.childContext {
    | Some(childContext) => Dict.copy(globalContext)->Dict.assign(childContext)
    | None => globalContext
    }
    let result = switch result {
    | Node({kind: Fragment(content), key: None}) => content
    | child => child
    }
    let nextDom = diffChildren(
      parentDom,
      result,
      newVnode,
      oldVnode,
      globalContext,
      namespace,
      commitQueue,
      oldDom,
      refQueue,
    )
    if component.renderCallbacks->Array.length > 0 {
      commitQueue->Array.push(component)
    }
    if component.bits->has(processingException) {
      component.bits = component.bits &&& ~~~(processingException ||| pendingError)
    }
    nextDom
  }
}

and diffText = (oldVnode, text, parentDom) =>
  switch oldVnode {
  | Some({dom: Some(dom), kind: TextNode(oldText)}) =>
    // Preact reads the falsy "" as "no old props", so an empty text is written again.
    if oldText !== text || oldText === "" {
      dom->Host.setData(text)
    }
    dom
  | _ => ownerDocument(parentDom)->Host.createTextNode(text)
  }

and diffElement = (
  newVnode,
  oldVnode,
  tag,
  newProps,
  content,
  globalContext,
  namespace,
  commitQueue,
  refQueue,
  parentDom,
) => {
  let namespace = switch (tag, namespace) {
  | ("svg", _) => Props.svgNamespace
  | (_, "") => Props.xhtmlNamespace
  | (_, namespace) => namespace
  }
  let dom = switch oldVnode {
  | Some({dom: Some(dom)}) => dom
  | _ => ownerDocument(parentDom)->Host.createElementNS(namespace, tag, parentDom)
  }
  let oldProps = switch oldVnode {
  | Some({kind: Element({props})}) => props
  | _ => noAttributes
  }

  oldProps->Dict.forEachWithKey((value, name) =>
    if !(newProps->Dict.has(name)) {
      Props.setProperty(dom, name, Null, Some(value), namespace)
    }
  )
  let inputValue = ref(None)
  let checked = ref(None)
  newProps->Dict.forEachWithKey((value, name) =>
    switch name {
    | "value" => inputValue := Some(value)
    | "checked" => checked := Some(value)
    | _ =>
      let oldValue = oldProps->Dict.get(name)
      if oldValue !== Some(value) {
        Props.setProperty(dom, name, value, oldValue, namespace)
      }
    }
  )

  let firstDom = switch oldVnode {
  | Some({children: Some(_)} as old) => firstDomFrom(old, 0)
  | _ => None
  }
  diffChildren(
    dom,
    content,
    newVnode,
    oldVnode,
    globalContext,
    namespace,
    commitQueue,
    firstDom,
    refQueue,
  )->ignore

  switch inputValue.contents {
  | None | Some(Null) => ()
  | Some(value) =>
    if value !== String(dom->Host.value) {
      Props.setProperty(dom, "value", value, oldProps->Dict.get("value"), namespace)
    }
  }
  switch checked.contents {
  | None | Some(Null) => ()
  | Some(value) =>
    if value !== Bool(dom->Host.checked) {
      Props.setProperty(dom, "checked", value, oldProps->Dict.get("checked"), namespace)
    }
  }
  dom
}

let commitRoot = (commitQueue, root, refQueue) => {
  refQueue->Array.forEach(({ref, node, owner}) => applyRef(ref, node, owner))
  options.commit->Option.forEach(hook => hook(root, commitQueue))
  commitQueue->Array.forEach(component =>
    try {
      let callbacks = component.renderCallbacks
      component.renderCallbacks = []
      callbacks->Array.forEach(callback =>
        switch callback {
        | Call(run) => run()
        | LayoutEffect(_) => ()
        }
      )
    } catch {
    | error => options.catchError(error, component.vnode->Option.flatMap(vnode => vnode.parent))
    }
  )
}
