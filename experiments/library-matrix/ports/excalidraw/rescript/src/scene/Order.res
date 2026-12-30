// element/fractionalIndex.ts: keeps the index of every element in line with the array order.

/** Elements without a valid index, and the positions of the elements that bound them. */
type gap = {lower: int, positions: array<int>, upper: int}

let indexAt = (elements, position) =>
  elements->Array.get(position)->Option.flatMap((element: Element.t) => element.index)

let isValid = (index: option<string>, predecessor: option<string>, successor: option<string>) =>
  switch (index, predecessor, successor) {
  | (None, _, _) => false
  | (Some(index), Some(predecessor), Some(successor)) => predecessor < index && index < successor
  | (Some(index), None, Some(successor)) => index < successor
  | (Some(index), Some(predecessor), None) => predecessor < index
  | (Some(_), None, None) => true
  }

let movedGaps = (elements, moved) => {
  let isMoved = position =>
    switch elements->Array.get(position) {
    | Some(element) => moved->Map.has(element.Element.id)
    | None => false
    }
  let gaps = []
  let position = ref(0)
  while position.contents < Array.length(elements) {
    if isMoved(position.contents) {
      let lower = position.contents - 1
      let positions = []
      while isMoved(position.contents) {
        positions->Array.push(position.contents)
        position := position.contents + 1
      }
      gaps->Array.push({lower, positions, upper: position.contents})
    } else {
      position := position.contents + 1
    }
  }
  gaps
}

let invalidGaps = elements => {
  let count = Array.length(elements)
  let lower = ref((None, -1))
  let upper = ref((None, 0))

  // The bounds are searched from the last ones that were found.
  let lowerBound = position => {
    let (_, lowerPosition) = lower.contents
    let bound = elements->indexAt(lowerPosition)
    let candidate = elements->indexAt(position - 1)
    switch (bound, candidate) {
    | (None, Some(_)) => (candidate, position - 1)
    | (Some(bound), Some(index)) if index > bound => (candidate, position - 1)
    | _ => (bound, lowerPosition)
    }
  }
  let upperBound = position => {
    let (_, upperPosition) = upper.contents
    let bound = elements->indexAt(upperPosition)
    let rec search = next =>
      if next >= count {
        (None, next)
      } else {
        let candidate = elements->indexAt(next)
        switch (bound, candidate) {
        | (None, Some(_)) => (candidate, next)
        | (Some(bound), Some(index)) if index > bound => (candidate, next)
        | _ => search(next + 1)
        }
      }
    switch bound {
    | Some(_) if position < upperPosition => (bound, upperPosition)
    | _ => search(upperPosition + 1)
    }
  }

  let gaps = []
  let position = ref(0)
  while position.contents < count {
    lower := lowerBound(position.contents)
    upper := upperBound(position.contents)
    let (predecessor, lowerPosition) = lower.contents
    let (successor, _) = upper.contents
    if elements->indexAt(position.contents)->isValid(predecessor, successor) {
      position := position.contents + 1
    } else {
      let positions = [position.contents]
      let rec extend = next =>
        if next < count {
          let (predecessor, _) as nextLower = lowerBound(next)
          let (successor, _) as nextUpper = upperBound(next)
          if elements->indexAt(next)->isValid(predecessor, successor) {
            next
          } else {
            lower := nextLower
            upper := nextUpper
            positions->Array.push(next)
            extend(next + 1)
          }
        } else {
          next
        }
      position := extend(position.contents + 1)
      let (_, upperPosition) = upper.contents
      gaps->Array.push({lower: lowerPosition, positions, upper: upperPosition})
    }
  }
  gaps
}

/** New indices for the elements in the gaps, in the order of the gaps. */
let generate = (elements, gaps) => {
  let indices = Map.make()
  gaps->Array.forEach(({lower, positions, upper}) => {
    let keys = OrderKey.manyBetween(
      elements->indexAt(lower),
      elements->indexAt(upper),
      Array.length(positions),
    )
    positions->Array.forEachWithIndex((position, i) =>
      indices->Map.set(elements->Array.getUnsafe(position), keys->Array.getUnsafe(i))
    )
  })
  indices
}

let assign = indices =>
  indices->Map.forEachWithKey((index, element) => Element.mutate(element, {index: index}))

/** Gives a new index to every element whose index does not fit its position. */
let syncInvalid = elements => assign(elements->generate(invalidGaps(elements)))

let areValid = elements =>
  elements->Array.everyWithIndex((element, position) =>
    element.Element.index->isValid(
      elements->indexAt(position - 1),
      elements->indexAt(position + 1),
    )
  )

/** Gives new indices to the moved elements only; to every wrong one if that is not enough. */
let syncMoved = (elements, moved) => {
  let indices = try {
    let indices = elements->generate(elements->movedGaps(moved))
    let candidates = elements->Array.map(element =>
      switch indices->Map.get(element) {
      | Some(_) as index => {...element, Element.index: index}
      | None => element
      }
    )
    areValid(candidates) ? Some(indices) : None
  } catch {
  | OrderKey.InvalidKey(_) => None
  }
  switch indices {
  | Some(indices) => assign(indices)
  | None => syncInvalid(elements)
  }
}

let compare = (a: Element.t, b: Element.t) =>
  switch (a.index, b.index) {
  | (Some(x), Some(y)) if x < y => Ordering.less
  | (Some(x), Some(y)) if x > y => Ordering.greater
  | _ => a.id < b.id ? Ordering.less : Ordering.greater
  }
