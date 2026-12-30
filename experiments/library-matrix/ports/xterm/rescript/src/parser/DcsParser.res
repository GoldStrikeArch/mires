// `DCS params intermediates final payload ST`.

type handler = (string, Params.t) => bool

type t = {
  handlers: Map.t<int, StringHandlers.t<handler>>,
  mutable active: StringHandlers.t<handler>,
  mutable params: Params.t,
}

let make = () => {handlers: Map.make(), active: [], params: Params.make()}

let register = (t, identifier, handler) => t.handlers->StringHandlers.register(identifier, handler)

let reset = t => {
  t.active->StringHandlers.start
  t.active = []
}

let hook = (t, identifier, params) => {
  t->reset
  t.handlers
  ->Map.get(identifier)
  ->Option.forEach(payloads => {
    t.active = payloads
    t.params = params->Params.clone
    payloads->StringHandlers.start
  })
}

let put = (t, codepoints, start, end) => t.active->StringHandlers.put(codepoints, start, end)

let unhook = (t, success) => {
  t.active->StringHandlers.end(success, (handler, data) => handler(data, t.params))
  t.active = []
}
