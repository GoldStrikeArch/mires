// The keyed `react-hooks` entry of js-framework-benchmark on @rescript/react: the four components
// and the driver of libraries/js-framework/reference.mjs.
open Store

@val @scope("document") external createElement: string => Dom.element = "createElement"
@val @scope("document") external body: Dom.element = "body"
@send external appendChild: (Dom.element, Dom.element) => unit = "appendChild"
@send external remove: Dom.element => unit = "remove"
@send external click: Dom.element => unit = "click"
@send external querySelector: (Dom.element, string) => Dom.element = "querySelector"
@send external querySelectorAll: (Dom.element, string) => array<Dom.element> = "querySelectorAll"
@get external innerHTML: Dom.element => string = "innerHTML"
@get external textContent: Dom.element => string = "textContent"
@get external childElementCount: Dom.element => int = "childElementCount"
@get external children: Dom.element => array<Dom.element> = "children"
@module("react-dom") external flushSync: (unit => unit) => unit = "flushSync"

// Record fields are emitted in the order of their type, and the bindings' DOM props put
// `aria-hidden` before `className` and `type` after `id`. These two records keep the reference's
// attribute order.
type iconProps = {className: string, @as("aria-hidden") ariaHidden: string}
type buttonProps = {
  @as("type") type_: string,
  className: string,
  id: string,
  onClick: ReactEvent.Mouse.t => unit,
  children: React.element,
}
@module("react/jsx-runtime") external jsxIcon: (@as("span") _, iconProps) => React.element = "jsx"
@module("react/jsx-runtime")
external jsxButton: (@as("button") _, buttonProps) => React.element = "jsx"

module Row = {
  @react.component
  let make = (~selected: bool, ~item: row, ~dispatch: action => unit) =>
    <tr className={selected ? "danger" : ""}>
      <td className="col-md-1"> {React.int(item.id)} </td>
      <td className="col-md-4">
        <a onClick={_ => dispatch(Select(item.id))}> {React.string(item.label)} </a>
      </td>
      <td className="col-md-1">
        <a onClick={_ => dispatch(Remove(item.id))}>
          {jsxIcon({className: "glyphicon glyphicon-remove", ariaHidden: "true"})}
        </a>
      </td>
      <td className="col-md-6" />
    </tr>

  let make = React.memoCustomCompareProps(make, (prev, next) =>
    prev.selected === next.selected && prev.item === next.item
  )
}

module Button = {
  @react.component
  let make = (~id, ~title, ~cb) =>
    <div className="col-sm-6 smallpad">
      {jsxButton({
        type_: "button",
        className: "btn btn-primary btn-block",
        id,
        onClick: cb,
        children: React.string(title),
      })}
    </div>
}

module Jumbotron = {
  @react.component
  let make = (~dispatch: action => unit) =>
    <div className="jumbotron">
      <div className="row">
        <div className="col-md-6">
          <h1> {React.string("React Hooks keyed")} </h1>
        </div>
        <div className="col-md-6">
          <div className="row">
            <Button id="run" title="Create 1,000 rows" cb={_ => dispatch(Run)} />
            <Button id="runlots" title="Create 10,000 rows" cb={_ => dispatch(RunLots)} />
            <Button id="add" title="Append 1,000 rows" cb={_ => dispatch(Add)} />
            <Button id="update" title="Update every 10th row" cb={_ => dispatch(Update)} />
            <Button id="clear" title="Clear" cb={_ => dispatch(Clear)} />
            <Button id="swaprows" title="Swap Rows" cb={_ => dispatch(SwapRows)} />
          </div>
        </div>
      </div>
    </div>

  let make = React.memoCustomCompareProps(make, (_, _) => true)
}

module Main = {
  @react.component
  let make = () => {
    let ({data, selected}, dispatch) = React.useReducer(reducer, initialState)
    <div className="container">
      <Jumbotron dispatch />
      <table className="table table-hover table-striped test-data">
        <tbody>
          {data
          ->Array.map(item =>
            <Row key={Int.toString(item.id)} item selected={selected === item.id} dispatch />
          )
          ->React.array}
        </tbody>
      </table>
      {jsxIcon({className: "preloadicon glyphicon glyphicon-remove", ariaHidden: "true"})}
    </div>
  }
}

type input = {seed: int, salt: int, rows: int, repeat: int, script: array<string>, detail: bool}
type cell
type entry
external int: int => cell = "%identity"
external text: string => cell = "%identity"
external cells: array<cell> => entry = "%identity"
external html: string => entry = "%identity"

let run = (input: input) => {
  reset(~seed=input.seed + input.salt, ~firstId=1 + input.salt, ~count=input.rows)
  let pick = mulberry32(input.seed)
  let host = createElement("div")
  appendChild(body, host)
  let root = ReactDOM.Client.createRoot(host)
  let click = node => flushSync(() => click(node))
  let finish = () => {
    flushSync(() => root->ReactDOM.Client.Root.unmount())
    remove(host)
  }
  let out = []
  try {
    flushSync(() => root->ReactDOM.Client.Root.render(<Main />))
    if input.detail {
      out->Array.push(html(innerHTML(host)))
    }
    let body = querySelector(host, "tbody")
    for _ in 1 to input.repeat {
      input.script->Array.forEach(op => {
        if op === "select" || op === "remove" {
          let count = childElementCount(body)
          if count > 0 {
            let index = Float.toInt(Math.floor(pick() * Int.toFloat(count)))
            let links = children(body)->Array.getUnsafe(index)->querySelectorAll("a")
            click(links->Array.getUnsafe(op === "select" ? 0 : 1))
          }
        } else {
          click(querySelector(host, "#" ++ op))
        }
        let count = childElementCount(body)
        let label = index => text(textContent(children(body)->Array.getUnsafe(index)))
        out->Array.push(
          cells(
            count === 0
              ? [int(0)]
              : [
                  int(count),
                  label(0),
                  label(count / 2),
                  label(count - 1),
                  int(Array.length(querySelectorAll(body, ".danger"))),
                ],
          ),
        )
        if input.detail {
          out->Array.push(html(innerHTML(host)))
        }
      })
    }
    finish()
    out
  } catch {
  | error =>
    finish()
    throw(error)
  }
}
