// The payload that OSC and DCS sequences share. Handlers return whether they handled the sequence; if
// not, the one registered before is asked.

// Longer payloads are dropped.
let payloadLimit = 10_000_000

type payload<'handler> = {
  handler: 'handler,
  mutable data: string,
  mutable hitLimit: bool,
}

// In the order of their registration.
type t<'handler> = array<payload<'handler>>

let register = (handlers: Map.t<int, t<'handler>>, id, handler) => {
  let payload = {handler, data: "", hitLimit: false}
  switch handlers->Map.get(id) {
  | Some(payloads) => payloads->Array.push(payload)
  | None => handlers->Map.set(id, [payload])
  }
}

let startOne = payload => {
  payload.data = ""
  payload.hitLimit = false
}

let start = (payloads: t<_>) => payloads->Array.forEach(startOne)

let putOne = (payload, text) =>
  if !payload.hitLimit {
    payload.data = payload.data ++ text
    if payload.data->String.length > payloadLimit {
      payload.data = ""
      payload.hitLimit = true
    }
  }

let codepointsToString = (codepoints, start, end) => {
  let text = ref("")
  for i in start to end - 1 {
    text := text.contents ++ String.fromCodePoint(codepoints->Ints.get(i))
  }
  text.contents
}

let put = (payloads: t<_>, codepoints, start, end) => {
  let text = codepointsToString(codepoints, start, end)
  payloads->Array.forEach(payload => payload->putOne(text))
}

// Runs the handlers if the string ended well, the newest first, until one handles it.
let end = (payloads: t<'handler>, success, run: ('handler, string) => bool) =>
  payloads
  ->Array.reduceRight(success, (isOpen, payload) => {
    let {handler, data, hitLimit} = payload
    let isHandled = isOpen && !hitLimit && run(handler, data)
    payload->startOne
    isOpen && !isHandled
  })
  ->ignore
