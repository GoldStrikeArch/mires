// Schemas around another schema.
open Types

let atLeastOptional = (inner: schema) =>
  LazyProp.make(Required, () => LazyProp.get(inner.optin) == Defaulted ? Defaulted : Optional)

let withValue = (inner: schema, extra) =>
  LazyProp.make(None, () =>
    LazyProp.get(inner.values)->Option.map(values => {
      let values = Set.fromIterator(values->Set.values)
      values->Set.add(extra)
      values
    })
  )

let optional = (inner: schema, checks) =>
  Schema.make(
    ~checks,
    ~parts=Schemas([inner]),
    ~optin=atLeastOptional(inner),
    ~optionalOut=LazyProp.known(true),
    ~values=withValue(inner, Undefined),
    (payload, context) =>
      if payload.value !== Undefined {
        inner.run(payload, context)
      } else {
        if LazyProp.get(inner.optin) == Defaulted {
          let result = inner.run(Issue.payload(payload.value), context)
          payload.value = Array.length(result.issues) > 0 ? Undefined : result.value
        }
        payload
      },
  )

let nullable = (inner: schema, checks) =>
  Schema.make(
    ~checks,
    ~parts=Schemas([inner]),
    ~optin=inner.optin,
    ~optionalOut=inner.optionalOut,
    ~values=withValue(inner, Null),
    (payload, context) => payload.value === Null ? payload : inner.run(payload, context),
  )

let default = (inner: schema, value, checks) =>
  Schema.make(
    ~checks,
    ~parts=Schemas([inner]),
    ~optin=LazyProp.known(Defaulted),
    ~values=inner.values,
    (payload, context) => {
      let result = payload.value === Undefined ? payload : inner.run(payload, context)
      if result.value === Undefined {
        result.value = Value.shallowClone(value)
      }
      result
    },
  )

// `catchValue` gets the finished issues, as in Zod.
let catch_ = (inner: schema, catchValue, checks) =>
  Schema.make(
    ~checks,
    ~parts=Schemas([inner]),
    ~optin=atLeastOptional(inner),
    ~optionalOut=inner.optionalOut,
    ~values=inner.values,
    (payload, context) => {
      let result = inner.run(Issue.payload(payload.value), context)
      if Array.length(result.issues) == 0 {
        payload.value = result.value
        if result.memo {
          payload.memo = true
        }
      } else {
        payload.value = catchValue(result.issues->Array.map(Issue.finalize))
      }
      payload
    },
  )

let transform = (change, checks) =>
  Schema.make(~checks, ~optin=LazyProp.known(Optional), (payload, context) => {
    Memo.guard(context, payload.value)
    payload.value = change(payload.value, payload)
    payload
  })

let pipe = (from: schema, to: schema, checks) =>
  Schema.make(
    ~checks,
    ~parts=Schemas([from, to]),
    ~optin=from.optin,
    ~optionalOut=to.optionalOut,
    ~values=from.values,
    ~propValues=from.propValues,
    (payload, context) => {
      let left = from.run(payload, context)
      let stops = left.issues->Array.some(({details}) =>
        switch details {
        | UnrecognizedKeys(_) => false
        | _ => true
        }
      )
      if stops {
        left.aborted = true
        left
      } else {
        to.run({value: left.value, issues: left.issues, aborted: false, memo: false}, context)
      }
    },
  )

let lazy_ = (getter, checks) => {
  let inner = {getter, cached: None}
  let resolve = () =>
    switch inner.cached {
    | Some(schema) => schema
    | None =>
      let schema = inner.getter()
      inner.cached = Some(schema)
      schema
    }
  Schema.make(
    ~checks,
    ~parts=Lazy(inner),
    ~optin=LazyProp.make(Required, () => LazyProp.get(resolve().optin)),
    ~optionalOut=LazyProp.make(false, () => LazyProp.get(resolve().optionalOut)),
    ~propValues=LazyProp.make(None, () => LazyProp.get(resolve().propValues)),
    (payload, context) => resolve().run(payload, context),
  )
}
