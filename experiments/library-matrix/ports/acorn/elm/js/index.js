// The JS host of the Elm port, which is a hybrid: it passes the input in and the result out, and tries
// the regular expression literals that Elm found, because Elm has no regular expressions. acorn tries
// each one as it reads it. Outgoing ports are synchronous in this build, so `response` is set when
// `send` returns.
import Elm from 'elm-program'

let app
let response

function isAccepted({ pattern, flags }) {
  try {
    new RegExp(pattern, flags)
    return true
  } catch {
    return false
  }
}

function instance() {
  if (!app) {
    app = Elm.Main.init()
    app.ports.tryRegExps.subscribe((files) => {
      app.ports.triedRegExps.send(files.map((regExps) => regExps.map(isAccepted)))
    })
    app.ports.response.subscribe((value) => {
      response = value
    })
  }
  return app
}

export function run(input) {
  response = undefined
  instance().ports.request.send(input)
  const answer = response
  response = undefined
  if (answer === undefined) throw new Error('the Elm port did not respond synchronously')
  if ('error' in answer) throw new TypeError(answer.error)
  return answer.ok
}
