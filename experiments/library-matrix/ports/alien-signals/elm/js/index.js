// Synchronous transport between the matrix harness and the Elm worker.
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
  if ('error' in response) throw new TypeError(response.error)
  const result = response.ok
  response = undefined
  return result
}
