open Model

let matchType = (match, nodeType) => {
  let rec find = i =>
    switch match.edges->Array.get(i) {
    | Some(edge) if edge.accepts === nodeType => Some(edge.next)
    | Some(_) => find(i + 1)
    | None => None
    }
  find(0)
}

let matchFragment = (match, fragment, ~start=0, ~end=Fragment.childCount(fragment)) => {
  let rec go = (match, i) =>
    if i >= end {
      Some(match)
    } else {
      switch match->matchType(Fragment.child(fragment, i).nodeType) {
      | Some(next) => go(next, i + 1)
      | None => None
      }
    }
  go(match, start)
}

let hasInlineContent = match =>
  switch match.edges->Array.get(0) {
  | Some({accepts}) => isInline(accepts)
  | None => false
  }

/** Whether there is a type that both accept next. */
let compatible = (a, b) =>
  a.edges->Array.some(({accepts}) => b.edges->Array.some(edge => edge.accepts === accepts))

let compatibleContent = (a: nodeType, b: nodeType) =>
  a === b || compatible(a.contentMatch, b.contentMatch)

let toString = match => {
  let seen = []
  let rec scan = match => {
    seen->Array.push(match)
    match.edges->Array.forEach(({next}) =>
      if !(seen->Array.includes(next)) {
        scan(next)
      }
    )
  }
  scan(match)
  seen
  ->Array.mapWithIndex((match, i) => {
    let edges =
      match.edges->Array.map(({accepts, next}) =>
        `${accepts.name}->${seen->Array.indexOf(next)->Int.toString}`
      )
    `${i->Int.toString}${match.validEnd ? "*" : " "} ${edges->Array.join(", ")}`
  })
  ->Array.join("\n")
}

let checkForDeadEnds = (match, source) => {
  let work = [match]
  let rec go = i =>
    switch work->Array.get(i) {
    | None => ()
    | Some(match) =>
      match.edges->Array.forEach(({next}) =>
        if !(work->Array.includes(next)) {
          work->Array.push(next)
        }
      )
      if !match.validEnd && !(match.edges->Array.some(({accepts}) => isGeneratable(accepts))) {
        let names = match.edges->Array.map(({accepts}) => accepts.name)->Array.join(", ")
        source->Expression.fail(
          `Only non-generatable nodes (${names}) in a required position (see https://prosemirror.net/docs/guide/#generatable)`,
        )
      }
      go(i + 1)
    }
  go(0)
}

let parse = (source, nodeTypes) =>
  switch Expression.parse(source, nodeTypes) {
  | None => emptyMatch
  | Some(expression) =>
    let match = expression->Automaton.compileNfa->Automaton.compileDfa
    checkForDeadEnds(match, source)
    match
  }

/** The shortest array of node types that `target` can be wrapped in to fit here. */
let computeWrapping = (match, target) => {
  let seen = Set.make()
  // Each state to look at, with the types that lead to it, the innermost first.
  let active = [(match, list{})]
  let rec search = () =>
    switch active->Array.shift {
    | None => None
    | Some((match, types)) if match->matchType(target)->Option.isSome =>
      Some(types->List.reverse->List.toArray)
    | Some((match, types)) =>
      match.edges->Array.forEach(({accepts: nodeType, next}) => {
        let isReachable = types == list{} || next.validEnd
        if (
          !isLeaf(nodeType) &&
          !hasRequiredAttrs(nodeType) &&
          !(seen->Set.has(nodeType.name)) &&
          isReachable
        ) {
          active->Array.push((nodeType.contentMatch, list{nodeType, ...types}))
          seen->Set.add(nodeType.name)
        }
      })
      search()
    }
  search()
}

let findWrapping = (match, target) =>
  switch match.wrappings->Array.find(((nodeType, _)) => nodeType === target) {
  | Some((_, wrapping)) => wrapping
  | None =>
    let wrapping = match->computeWrapping(target)
    match.wrappings->Array.push((target, wrapping))
    wrapping
  }
