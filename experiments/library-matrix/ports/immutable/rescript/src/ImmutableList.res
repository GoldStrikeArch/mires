// List.js of Immutable.js 5.2.1 for int values: a 32-way trie of fixed-depth leaves plus a tail
// node with the last one to 32 values. `origin` and `capacity` are the raw indices of the first
// value and of the end, so shifting and unshifting move the origin.

/** `OwnerID`: compared by identity. */
type owner = {mutable session: unit}
let makeOwner = () => {session: ()}

let shiftStep = 5
let size = 32
let mask = 31
let maxListSize = 1073741824

/** `VNode`: the array holds nodes on inner levels and values on level 0, and may be shorter than
    32 or have holes, as in the original. */
type rec vnode = {array: array<slot>, owner: option<owner>}
@unboxed and slot = | @as(undefined) Empty | Value(int) | Node(vnode)

type t = {
  mutable size: int,
  mutable origin: int,
  mutable capacity: int,
  mutable level: int,
  mutable root: option<vnode>,
  mutable tail: option<vnode>,
  mutable owner: option<owner>,
  mutable altered: bool,
}

let makeList = (origin, capacity, level, root, tail, owner) => {
  size: capacity - origin,
  origin,
  capacity,
  level,
  root,
  tail,
  owner,
  altered: false,
}

let empty = () => makeList(0, 0, shiftStep, None, None, None)

let tailOffset = size => size < 32 ? 0 : size - 1 >>> shiftStep << shiftStep

let isEmptyNode = node => node.array->Array.length === 0

let childAt = (node, idx) =>
  switch node.array->Array.getUnsafe(idx) {
  | Node(child) => Some(child)
  | Empty | Value(_) => None
  }

let toSlot = node =>
  switch node {
  | Some(node) => Node(node)
  | None => Empty
  }

let editable = (node: option<vnode>, owner) =>
  switch node {
  | Some(node) if owner !== None && owner === node.owner => node
  | Some(node) => {array: node.array->Array.copy, owner}
  | None => {array: [], owner}
  }

let rec removeBefore = (node, owner, level, index) => {
  let length = node.array->Array.length
  if (index &&& (1 << level + shiftStep) - 1) === 0 || length === 0 {
    node
  } else {
    let originIndex = index >>> level &&& mask
    if originIndex >= length {
      {array: [], owner}
    } else {
      let removingFirst = originIndex === 0
      let oldChild = level > 0 ? node->childAt(originIndex) : None
      let newChild = switch oldChild {
      | Some(child) => Some(child->removeBefore(owner, level - shiftStep, index))
      | None => None
      }
      if removingFirst && (newChild === None || newChild === oldChild) {
        node
      } else {
        let editable = Some(node)->editable(owner)
        for i in 0 to originIndex - 1 {
          editable.array->Array.setUnsafe(i, Empty)
        }
        switch newChild {
        | Some(child) => editable.array->Array.setUnsafe(originIndex, Node(child))
        | None => ()
        }
        editable
      }
    }
  }
}

let rec removeAfter = (node, owner, level, index) => {
  let length = node.array->Array.length
  if index === (level > 0 ? 1 << level + shiftStep : size) || length === 0 {
    node
  } else {
    let sizeIndex = index - 1 >>> level &&& mask
    if sizeIndex >= length {
      node
    } else {
      let oldChild = level > 0 ? node->childAt(sizeIndex) : None
      let newChild = switch oldChild {
      | Some(child) => Some(child->removeAfter(owner, level - shiftStep, index))
      | None => None
      }
      if level > 0 && newChild === oldChild && sizeIndex === length - 1 {
        node
      } else {
        let editable = Some(node)->editable(owner)
        editable.array->Array.splice(~start=sizeIndex + 1, ~remove=length, ~insert=[])
        switch newChild {
        | Some(child) => editable.array->Array.setUnsafe(sizeIndex, Node(child))
        | None => ()
        }
        editable
      }
    }
  }
}

/** The leaf that holds the raw index, or None for a region without one. */
let listNodeFor = (list, rawIndex) =>
  if rawIndex >= tailOffset(list.capacity) {
    list.tail
  } else if rawIndex < 1 << list.level + shiftStep {
    let node = ref(list.root)
    let level = ref(list.level)
    while node.contents !== None && level.contents > 0 {
      node := switch node.contents {
        | Some(node) => node->childAt(rawIndex >>> level.contents &&& mask)
        | None => None
        }
      level := level.contents - shiftStep
    }
    node.contents
  } else {
    None
  }

/** Never returns the node itself unless the value was there already. */
let rec updateVNode = (node, owner, level, index, value, didAlter) => {
  let idx = index >>> level &&& mask
  if level > 0 {
    let lowerNode = switch node {
    | Some(node) => node->childAt(idx)
    | None => None
    }
    let newLowerNode = lowerNode->updateVNode(owner, level - shiftStep, index, value, didAlter)
    if newLowerNode === lowerNode {
      node
    } else {
      let newNode = node->editable(owner)
      newNode.array->Array.setUnsafe(idx, toSlot(newLowerNode))
      Some(newNode)
    }
  } else {
    switch node {
    | Some({array}) if idx < array->Array.length && array->Array.getUnsafe(idx) === Value(value) =>
      node
    | _ =>
      didAlter := true
      let newNode = node->editable(owner)
      newNode.array->Array.setUnsafe(idx, Value(value))
      Some(newNode)
    }
  }
}

let levelCapacity = exp => exp < 31 ? Int.toFloat(1 << exp) : 2. ** Int.toFloat(exp)

let clear = list =>
  if list.size === 0 {
    list
  } else if list.owner !== None {
    list.size = 0
    list.origin = 0
    list.capacity = 0
    list.level = shiftStep
    list.root = None
    list.tail = None
    list.altered = true
    list
  } else {
    empty()
  }

/** `validateListBoundsRequest`: keeps the origin and the capacity in the trie's 32-bit range. */
let validateBounds = (origin, capacity) =>
  if capacity > maxListSize || origin < -maxListSize || capacity - origin > maxListSize {
    JsError.RangeError.throwWithMessage(
      "Invalid List size: a List cannot hold more than 1073741824 (2 ** 30) values.",
    )
  }

/** Moves the start by `start` and sets the end: relative to the old end when `end` is negative,
    unchanged when it is None. */
let setListBounds = (list, start, end) => {
  let owner = list.owner === None ? Some(makeOwner()) : list.owner
  let oldOrigin = ref(list.origin)
  let oldCapacity = ref(list.capacity)
  let newOrigin = ref(oldOrigin.contents + start)
  let newCapacity = ref(
    switch end {
    | None => oldCapacity.contents
    | Some(end) => end < 0 ? oldCapacity.contents + end : oldOrigin.contents + end
    },
  )
  validateBounds(newOrigin.contents, newCapacity.contents)

  if newOrigin.contents === oldOrigin.contents && newCapacity.contents === oldCapacity.contents {
    list
  } else if newOrigin.contents >= newCapacity.contents {
    // If it's going to end after it starts, it's empty.
    clear(list)
  } else {
    let newLevel = ref(list.level)
    let newRoot = ref(list.root)

    // A new origin below zero needs a higher root, which shifts every raw index.
    let offsetShift = ref(0)
    while newOrigin.contents + offsetShift.contents < 0 {
      newRoot :=
        Some({
          array: switch newRoot.contents {
          | Some(root) if !isEmptyNode(root) => [Empty, Node(root)]
          | _ => []
          },
          owner,
        })
      newLevel := newLevel.contents + shiftStep
      offsetShift := offsetShift.contents + (1 << newLevel.contents)
    }
    if offsetShift.contents !== 0 {
      newOrigin := newOrigin.contents + offsetShift.contents
      oldOrigin := oldOrigin.contents + offsetShift.contents
      newCapacity := newCapacity.contents + offsetShift.contents
      oldCapacity := oldCapacity.contents + offsetShift.contents
    }

    let oldTailOffset = tailOffset(oldCapacity.contents)
    let newTailOffset = tailOffset(newCapacity.contents)

    // A new size might need a higher root.
    while Int.toFloat(newTailOffset) >= levelCapacity(newLevel.contents + shiftStep) {
      newRoot :=
        Some({
          array: switch newRoot.contents {
          | Some(root) if !isEmptyNode(root) => [Node(root)]
          | _ => []
          },
          owner,
        })
      newLevel := newLevel.contents + shiftStep
    }

    // Locate or create the new tail.
    let oldTail = list.tail
    let newTail = ref(
      if newTailOffset < oldTailOffset {
        list->listNodeFor(newCapacity.contents - 1)
      } else if newTailOffset > oldTailOffset {
        Some({array: [], owner})
      } else {
        oldTail
      },
    )

    // Merge the old tail into the trie.
    switch oldTail {
    | Some(tail)
      if newTailOffset > oldTailOffset &&
      newOrigin.contents < oldCapacity.contents &&
      !isEmptyNode(tail) =>
      let root = newRoot.contents->editable(owner)
      newRoot := Some(root)
      let node = ref(root)
      let level = ref(newLevel.contents)
      while level.contents > shiftStep {
        let idx = oldTailOffset >>> level.contents &&& mask
        let child = node.contents->childAt(idx)->editable(owner)
        node.contents.array->Array.setUnsafe(idx, Node(child))
        node := child
        level := level.contents - shiftStep
      }
      node.contents.array->Array.setUnsafe(oldTailOffset >>> shiftStep &&& mask, Node(tail))
    | _ => ()
    }

    // If the size has been reduced, the tail may need a trim.
    if newCapacity.contents < oldCapacity.contents {
      switch newTail.contents {
      | Some(tail) => newTail := Some(tail->removeAfter(owner, 0, newCapacity.contents))
      | None => ()
      }
    }

    if newOrigin.contents >= newTailOffset {
      // The new origin is within the tail: no root is needed.
      newOrigin := newOrigin.contents - newTailOffset
      newCapacity := newCapacity.contents - newTailOffset
      newLevel := shiftStep
      newRoot := None
      switch newTail.contents {
      | Some(tail) => newTail := Some(tail->removeBefore(owner, 0, newOrigin.contents))
      | None => ()
      }
    } else if newOrigin.contents > oldOrigin.contents || newTailOffset < oldTailOffset {
      // The root has been trimmed: find the top node of what is left.
      offsetShift := 0
      let searching = ref(true)
      while searching.contents {
        switch newRoot.contents {
        | None => searching := false
        | Some(root) =>
          let beginIndex = newOrigin.contents >>> newLevel.contents &&& mask
          if beginIndex !== newTailOffset >>> newLevel.contents {
            searching := false
          } else {
            offsetShift := offsetShift.contents + (1 << newLevel.contents) * beginIndex
            newLevel := newLevel.contents - shiftStep
            newRoot := root->childAt(beginIndex)
          }
        }
      }

      // Trim the new sides of the new root.
      switch newRoot.contents {
      | Some(root) if newOrigin.contents > oldOrigin.contents =>
        newRoot :=
          Some(
            root->removeBefore(owner, newLevel.contents, newOrigin.contents - offsetShift.contents),
          )
      | _ => ()
      }
      switch newRoot.contents {
      | Some(root) if newTailOffset < oldTailOffset =>
        newRoot :=
          Some(root->removeAfter(owner, newLevel.contents, newTailOffset - offsetShift.contents))
      | _ => ()
      }
      if offsetShift.contents !== 0 {
        newOrigin := newOrigin.contents - offsetShift.contents
        newCapacity := newCapacity.contents - offsetShift.contents
      }
    }

    if list.owner !== None {
      list.size = newCapacity.contents - newOrigin.contents
      list.origin = newOrigin.contents
      list.capacity = newCapacity.contents
      list.level = newLevel.contents
      list.root = newRoot.contents
      list.tail = newTail.contents
      list.altered = true
      list
    } else {
      makeList(
        newOrigin.contents,
        newCapacity.contents,
        newLevel.contents,
        newRoot.contents,
        newTail.contents,
        None,
      )
    }
  }
}

let ensureOwner = (list, owner) =>
  if owner === list.owner {
    list
  } else if owner !== None {
    makeList(list.origin, list.capacity, list.level, list.root, list.tail, owner)
  } else if list.size === 0 {
    empty()
  } else {
    list.owner = None
    list.altered = false
    list
  }

let withMutations = (list, fn) => {
  let draft = list.owner === None ? list->ensureOwner(Some(makeOwner())) : list
  fn(draft)
  draft.altered ? draft->ensureOwner(list.owner) : list
}

/** `wrapIndex`: a negative index counts from the end. */
let wrapIndex = (list, index) => index < 0 ? list.size + index : index

let get = (list, index, notSet) => {
  let index = list->wrapIndex(index)
  if index >= 0 && index < list.size {
    let index = index + list.origin
    switch list->listNodeFor(index) {
    | Some({array}) =>
      switch array->Array.getUnsafe(index &&& mask) {
      | Value(value) => value
      | Empty | Node(_) => notSet
      }
    | None => notSet
    }
  } else {
    notSet
  }
}

let rec set = (list, index, value) => {
  let index = list->wrapIndex(index)
  if index >= list.size || index < 0 {
    list->withMutations(list =>
      if index < 0 {
        list->setListBounds(index, None)->set(0, value)->ignore
      } else {
        list->setListBounds(0, Some(index + 1))->set(index, value)->ignore
      }
    )
  } else {
    let index = index + list.origin
    let didAlter = ref(false)
    let inTail = index >= tailOffset(list.capacity)
    let newTail = inTail
      ? list.tail->updateVNode(list.owner, 0, index, value, didAlter)
      : list.tail
    let newRoot = inTail
      ? list.root
      : list.root->updateVNode(list.owner, list.level, index, value, didAlter)
    if !didAlter.contents {
      list
    } else if list.owner !== None {
      list.root = newRoot
      list.tail = newTail
      list.altered = true
      list
    } else {
      makeList(list.origin, list.capacity, list.level, newRoot, newTail, None)
    }
  }
}

let push = (list, value) => {
  let oldSize = list.size
  list->withMutations(list => {
    list->setListBounds(0, Some(oldSize + 1))->ignore
    list->set(oldSize, value)->ignore
  })
}

let pop = list => list->setListBounds(0, Some(-1))

let unshift = (list, value) =>
  list->withMutations(list => {
    list->setListBounds(-1, None)->ignore
    list->set(0, value)->ignore
  })

let shift = list => list->setListBounds(1, None)

let resolveIndex = (index, size) =>
  index < 0 ? Math.Int.max(0, size + index) : Math.Int.min(size, index)

let slice = (list, start, end) => {
  let size = list.size
  if (start === 0 || start <= -size) && end >= size {
    list
  } else {
    list->setListBounds(resolveIndex(start, size), Some(resolveIndex(end, size)))
  }
}

/** `iterateList`: a function that returns the next value, and None at the end. */
let iterateList = list => {
  let left = list.origin
  let right = list.capacity
  let tailPos = tailOffset(right)

  let rec iterateNodeOrLeaf = (node, level, offset) =>
    level === 0 ? iterateLeaf(node, offset) : iterateNode(node, level, offset)

  and iterateLeaf = (node, offset) => {
    let node = offset === tailPos ? list.tail : node
    let from = ref(offset > left ? 0 : left - offset)
    let to = Math.Int.min(right - offset, size)
    () =>
      if from.contents === to {
        None
      } else {
        let idx = from.contents
        from := idx + 1
        switch node {
        | Some({array}) =>
          switch array->Array.getUnsafe(idx) {
          | Value(value) => Some(value)
          | Empty | Node(_) => None
          }
        | None => None
        }
      }
  }

  and iterateNode = (node, level, offset) => {
    let values = ref(None)
    let from = ref(offset > left ? 0 : left - offset >> level)
    let to = Math.Int.min((right - offset >> level) + 1, size)
    let rec next = () => {
      let value = switch values.contents {
      | Some(values) => values()
      | None => None
      }
      if value !== None {
        value
      } else if from.contents === to {
        None
      } else {
        let idx = from.contents
        from := idx + 1
        let child = switch node {
        | Some(node) => node->childAt(idx)
        | None => None
        }
        values := Some(iterateNodeOrLeaf(child, level - shiftStep, offset + (idx << level)))
        next()
      }
    }
    next
  }

  iterateNodeOrLeaf(list.root, list.level, 0)
}

let forEach = (list, fn) => {
  let values = iterateList(list)
  let value = ref(values())
  while value.contents !== None {
    switch value.contents {
    | Some(current) => fn(current)
    | None => ()
    }
    value := values()
  }
}
