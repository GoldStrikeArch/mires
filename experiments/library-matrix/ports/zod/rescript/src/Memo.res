// Zod's memoizer: a recursive container parses each input object once per call, which is what lets
// cyclic input end. A container that is not recursive takes its memo out on the first parse.
open Types

// How sure the walk is that a schema contains itself; the surest answer of the parts wins.
type recursion = NotRecursive | Assumed | Proven

let rank = recursion =>
  switch recursion {
  | NotRecursive => 0
  | Assumed => 1
  | Proven => 2
  }

let recursive: WeakMap.t<schema, bool> = WeakMap.make()

// Zod's `isRecursive`: whether the schema's parts lead back to it.
let rec isRecursive = (schema, stack) =>
  switch recursive->WeakMap.get(schema) {
  | Some(true) => Proven
  | Some(false) => NotRecursive
  | None if stack->Set.has(schema) => Proven
  | None =>
    stack->Set.add(schema)
    let result = ref(NotRecursive)
    let check = part =>
      if result.contents != Proven {
        let answer = isRecursive(part, stack)
        if rank(answer) > rank(result.contents) {
          result := answer
        }
      }
    switch schema.parts {
    | Leaf | Never => ()
    | Shape(shape, catchall) =>
      shape->Dict.valuesToArray->Array.forEach(check)
      catchall->Option.forEach(check)
    | Schemas(parts) => parts->Array.forEach(check)
    | Lazy({cached: Some(inner)}) => check(inner)
    | Lazy({cached: None}) => result := Assumed
    }
    stack->Set.delete(schema)->ignore
    // An assumed answer must not outlive the resolution that settles it.
    if result.contents != Assumed {
      recursive->WeakMap.set(schema, result.contents == Proven)->ignore
    }
    result.contents
  }

let cloneIssues = issues =>
  issues->Array.map((issue: issue) => {...issue, path: issue.path->Option.map(path => path->Array.copy)})

// Set right before a container parses and cleared right after, so that `alloc` registers only for
// the visit in progress.
let handoff: ref<option<bucket>> = ref(None)
let opened: array<entry> = []

// Registers the empty output of the container that is being parsed.
let alloc = (input, output) => {
  switch handoff.contents {
  | Some(bucket) =>
    handoff := None
    let entry = {output, issues: None}
    bucket->WeakMap.set(input, entry)->ignore
    opened->Array.push(entry)
  | None => ()
  }
  output
}

let bucketFor = (context, schema) => {
  let buckets = switch context.buckets {
  | Some(buckets) => buckets
  | None =>
    let buckets = WeakMap.make()
    context.buckets = Some(buckets)
    buckets
  }
  switch buckets->WeakMap.get(schema) {
  | Some(bucket) => bucket
  | None =>
    let bucket = WeakMap.make()
    buckets->WeakMap.set(schema, bucket)->ignore
    bucket
  }
}

let recall = (payload, context, entry) => {
  payload.value = entry.output
  switch entry.issues {
  | Some(issues) => payload.issues->Array.pushMany(cloneIssues(issues))
  | None =>
    payload.memo = true
    let edges = switch context.backEdges {
    | Some(edges) => edges
    | None =>
      let edges = WeakSet.make()
      context.backEdges = Some(edges)
      edges
    }
    edges->WeakSet.add(entry.output)->ignore
  }
  payload
}

// Wraps the parser of a container.
let attach = schema => {
  let base = schema.parse
  let known = ref(false)
  let rechecked = ref(false)
  let last: ref<option<(context, bucket)>> = ref(None)

  let bucket = context =>
    switch last.contents {
    | Some((known, bucket)) if known === context => bucket
    | _ =>
      let bucket = bucketFor(context, schema)
      last := Some((context, bucket))
      bucket
    }

  let visit = (payload, context) =>
    switch payload.value {
    | (Object(_) | Array(_)) as input =>
      let bucket = bucket(context)
      switch bucket->WeakMap.get(input) {
      | Some(entry) => recall(payload, context, entry)
      | None =>
        handoff := Some(bucket)
        let depth = Array.length(opened)
        let result = base(payload, context)
        handoff := None
        // A container that rejected its input outright allocated nothing.
        if Array.length(opened) > depth {
          opened->Array.pop->Option.forEach(entry => entry.issues = Some(cloneIssues(result.issues)))
        }
        result
      }
    | _ => base(payload, context)
    }

  let rec wrapped = (payload, context) =>
    if known.contents {
      visit(payload, context)
    } else {
      switch isRecursive(schema, Set.make()) {
      | NotRecursive =>
        schema.parse = base
        if schema.run === wrapped {
          schema.run = base
        }
        base(payload, context)
      | Assumed if !rechecked.contents =>
        rechecked := true
        visit(payload, context)
      | Assumed | Proven =>
        known := true
        visit(payload, context)
      }
    }

  schema.parse = wrapped
  if schema.run === base {
    schema.run = wrapped
  }
  schema
}

// Stops a transform that would read a container before it is finished.
let guard = (context, value) =>
  switch (context.backEdges, value) {
  | (Some(edges), Value.Object(_) | Array(_)) if edges->WeakSet.has(value) =>
    JsError.throwWithMessage("Cannot parse a reference cycle that closes through a transform")
  | _ => ()
  }
