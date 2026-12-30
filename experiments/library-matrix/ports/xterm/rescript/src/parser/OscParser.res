// `OSC id ; payload ST`.

type handler = string => bool

type state =
  | Start
  | Id
  | Payload(StringHandlers.t<handler>)
  | Abort

type t = {
  handlers: Map.t<int, StringHandlers.t<handler>>,
  mutable state: state,
  mutable id: int,
}

let make = () => {handlers: Map.make(), state: Start, id: -1}

let register = (t, id, handler) => t.handlers->StringHandlers.register(id, handler)

let clear = t => {
  t.id = -1
  t.state = Start
}

let reset = t => {
  switch t.state {
  | Payload(payloads) => payloads->StringHandlers.start
  | Start | Id | Abort => ()
  }
  t->clear
}

let start = t => {
  t->reset
  t.state = Id
}

let startPayload = t => {
  let payloads = t.handlers->Map.get(t.id)->Option.getOr([])
  payloads->StringHandlers.start
  t.state = Payload(payloads)
}

let put = (t, codepoints, start, end) => {
  let position = ref(start)
  while t.state === Id && position.contents < end {
    let code = codepoints->Ints.get(position.contents)
    position := position.contents + 1
    if code === 0x3b {
      t->startPayload
    } else if code >= 0x30 && code <= 0x39 {
      t.id = Params.appendDigit(Math.Int.max(t.id, 0), code - 0x30)
    } else {
      t.state = Abort
    }
  }
  switch t.state {
  | Payload(payloads) if position.contents < end =>
    payloads->StringHandlers.put(codepoints, position.contents, end)
  | _ => ()
  }
}

let end = (t, success) => {
  if t.state === Id {
    t->startPayload
  }
  switch t.state {
  | Payload(payloads) => payloads->StringHandlers.end(success, (handler, data) => handler(data))
  | Start | Id | Abort => ()
  }
  t->clear
}
