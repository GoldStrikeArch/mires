// Compiles a content expression to an automaton: first a nondeterministic one, then the
// deterministic one that content is matched with.

open Model

/** `term` is None for an edge that consumes nothing. */
type nfaEdge = {term: option<nodeType>, mutable to: int}

/** The states as arrays of edges. The first is the entry, and the last the success state. The order
    of the edges is significant: it decides which content is generated to fill a node. */
type nfa = array<array<nfaEdge>>

let unconnected = -1

let compileNfa = (expression): nfa => {
  let nfa = [[]]
  let addState = () => {
    nfa->Array.push([])
    nfa->Array.length - 1
  }
  let addEdge = (from, ~to=unconnected, ~term=?) => {
    let edge = {term, to}
    nfa->Array.getUnsafe(from)->Array.push(edge)
    edge
  }
  let connect = (edges, to) => edges->Array.forEach(edge => edge.to = to)

  // Returns the edges that leave the compiled expression, for the caller to connect.
  let rec compile = (expression: Expression.t, from) =>
    switch expression {
    | Choice(options) => options->Array.flatMap(option => option->compile(from))
    | Sequence(parts) =>
      parts->Array.reduceWithIndex([], (edges, part, i) => {
        let from = if i == 0 {
          from
        } else {
          let next = addState()
          connect(edges, next)
          next
        }
        part->compile(from)
      })
    | Star(inner) =>
      let loop = addState()
      from->addEdge(~to=loop)->ignore
      inner->compile(loop)->connect(loop)
      [loop->addEdge]
    | Plus(inner) =>
      let loop = addState()
      inner->compile(from)->connect(loop)
      inner->compile(loop)->connect(loop)
      [loop->addEdge]
    | Optional(inner) => [from->addEdge]->Array.concat(inner->compile(from))
    | Range({min, max, inner}) =>
      let state = ref(from)
      for _ in 1 to min {
        let next = addState()
        inner->compile(state.contents)->connect(next)
        state := next
      }
      switch max {
      | None => inner->compile(state.contents)->connect(state.contents)
      | Some(max) =>
        for _ in min + 1 to max {
          let next = addState()
          state.contents->addEdge(~to=next)->ignore
          inner->compile(state.contents)->connect(next)
          state := next
        }
      }
      [state.contents->addEdge]
    | Name(nodeType) => [from->addEdge(~term=nodeType)]
    }

  let edges = expression->compile(0)
  connect(edges, addState())
  nfa
}

let descending = states => states->Array.toSorted((a, b) => Int.compare(b, a))

/** The states that `state` reaches through empty edges, in descending order. States with a single
    empty edge are left out, as they would only lead to duplicated states. */
let reachable = (nfa: nfa, state) => {
  let found = []
  let rec scan = state =>
    switch nfa->Array.getUnsafe(state) {
    | [{term: None, to}] => scan(to)
    | edges =>
      found->Array.push(state)
      edges->Array.forEach(({term, to}) =>
        if term->Option.isNone && !(found->Array.includes(to)) {
          scan(to)
        }
      )
    }
  scan(state)
  descending(found)
}

let compileDfa = (nfa: nfa) => {
  let labeled = Dict.make()
  let label = states => states->Array.map(state => state->Int.toString)->Array.join(",")

  // The states that each type leads to.
  let transitions = states => {
    let out = []
    states->Array.forEach(state =>
      nfa
      ->Array.getUnsafe(state)
      ->Array.forEach(({term, to}) =>
        switch term {
        | None => ()
        | Some(nodeType) =>
          let targets = reachable(nfa, to)
          switch out->Array.find(((known, _)) => known === nodeType) {
          | None => out->Array.push((nodeType, targets))
          | Some((_, known)) =>
            targets->Array.forEach(
              target =>
                if !(known->Array.includes(target)) {
                  known->Array.push(target)
                },
            )
          }
        }
      )
    )
    out
  }

  let rec explore = states => {
    let state = makeMatch(~validEnd=states->Array.includes(nfa->Array.length - 1))
    labeled->Dict.set(label(states), state)
    transitions(states)->Array.forEach(((nodeType, targets)) => {
      let targets = descending(targets)
      let next = switch labeled->Dict.get(label(targets)) {
      | Some(next) => next
      | None => explore(targets)
      }
      state.edges->Array.push({accepts: nodeType, next})
    })
    state
  }
  explore(reachable(nfa, 0))
}
