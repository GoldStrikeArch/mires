import Elm from 'elm-program'

let request
let reply

export const connect = () => {
  const { ports } = Elm.Main.init()
  ports.reply.subscribe((value) => { reply = value })
  request = ports.request
}

// Elm replies inside the send (see languages/elm/build.mjs).
export const ask = (type, message) => {
  reply = undefined
  request.send({ type, ...message })
  if (reply === undefined) throw new Error(`Elm did not reply to ${type}`)
  if (reply?.error) throw new Error(reply.error)
  return reply
}
