// Elm owns schema construction and validation. This host supplies native URL
// and RegExp operations and an undefined value for absent properties.
import Elm from 'elm-program'

let app
let response
const patterns = new Map()

function instance() {
  if (!app) {
    app = Elm.Main.init()
    app.ports.compile.subscribe((pairs) => {
      let error = null
      try {
        for (const [source, flags] of pairs) {
          if (!patterns.has(source)) patterns.set(source, new Map())
          patterns.get(source).set(flags, new RegExp(source, flags))
        }
      } catch (failure) {
        error = failure.message
      }
      app.ports.compiled.send(error)
    })
    app.ports.ask.subscribe((queries) => {
      app.ports.answered.send(queries.map(([pattern, text]) => {
        if (pattern === null) return [URL.canParse(text), '']
        const [source, flags] = pattern
        const regex = patterns.get(source).get(flags)
        regex.lastIndex = 0
        const passed = regex.test(text)
        return [passed, passed ? '' : String(regex)]
      }))
    })
    app.ports.response.subscribe((value) => {
      response = value
    })
  }
  return app
}

// Outgoing ports are synchronous in this build.
export function run(input) {
  try {
    instance().ports.request.send({ input, undefined })
    if (response === undefined) throw new Error('the Elm port did not respond synchronously')
    if ('error' in response) throw new Error(response.error)
    return response.ok
  } finally {
    response = undefined
    patterns.clear()
  }
}
