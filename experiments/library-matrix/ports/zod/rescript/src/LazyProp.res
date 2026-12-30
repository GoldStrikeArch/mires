// Zod's `defineLazyInternal`: a fact about a schema, computed on first read and then kept.

type state<'a> = Unread | Reading | Known('a)
type t<'a> = {mutable state: state<'a>, default: 'a, compute: unit => 'a}

// Whether the computation in progress read a fact that is itself being computed.
let broke = ref(false)

let make = (default, compute) => {state: Unread, default, compute}
let known = value => {state: Known(value), default: value, compute: () => value}

// A recursive read gives the default, and what was computed from it is not kept.
let get = prop =>
  switch prop.state {
  | Known(value) => value
  | Reading =>
    broke := true
    prop.default
  | Unread =>
    prop.state = Reading
    let outer = broke.contents
    broke := false
    let value = prop.compute()
    prop.state = broke.contents ? Unread : Known(value)
    broke := broke.contents || outer
    value
  }
