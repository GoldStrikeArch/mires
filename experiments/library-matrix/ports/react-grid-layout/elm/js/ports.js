import Elm from 'elm-program'

let request
let answer

export const connect = () => {
  const { ports } = Elm.Main.init()
  ports.reply.subscribe((value) => { answer = value })
  request = ports.request
}

// Elm answers inside the send (see languages/elm/build.mjs).
export const ask = (type, message) => {
  answer = undefined
  request.send({ type, ...message })
  if (answer === undefined) throw new Error(`Elm did not answer ${type}`)
  return answer
}
