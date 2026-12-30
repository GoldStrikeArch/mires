// JS host of the Elm port: it moves the input and the result through the port pair of src/Main.elm
// and holds no terminal logic. `elm-program` is the compiled Elm module, which the builder supplies;
// its packaging delivers outgoing port messages synchronously (languages/elm/build.mjs).
//
// `app` is the one Platform.worker, whose model is `()`, so nothing survives a call; `response` is
// where the answer to the current request lands.
import Elm from 'elm-program'

let app
let response

function instance() {
  if (!app) {
    app = Elm.Main.init()
    app.ports.response.subscribe((value) => {
      response = value
    })
  }
  return app
}

export function run(input) {
  response = undefined
  instance().ports.request.send(input)
  if (response === undefined) throw new Error('the Elm port did not respond synchronously')
  if ('error' in response) throw new Error(response.error)
  return response.ok
}
