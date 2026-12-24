// The keyed `react-hooks` entry of js-framework-benchmark in Scala.js: the four components and the
// driver of libraries/js-framework/reference.mjs.
package jsframework

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal
import scala.scalajs.js.annotation.JSExportTopLevel

import JsxRuntime.{jsx, jsxs}

type Dispatch = js.Function1[Action, Unit]

trait RowProps extends js.Object:
  val item: Row
  val selected: Boolean
  val dispatch: Dispatch

trait ButtonProps extends js.Object:
  val id: String
  val title: String
  val cb: js.Function0[Unit]

trait JumbotronProps extends js.Object:
  val dispatch: Dispatch

trait Input extends js.Object:
  val seed: Int
  val salt: Int
  val rows: Int
  val repeat: Int
  val script: js.Array[String]
  val detail: Boolean

// `literal` compiles to a JS object literal; `new js.Object { val … }` would add closures and a
// second write of every field to each element.
private def icon(name: String): Element = jsx("span", literal(className = name, `aria-hidden` = "true"))

val RowView: Component[RowProps] = React.memo(
  props =>
    val item = props.item
    val dispatch = props.dispatch
    val select: js.Function0[Unit] = () => dispatch(Action.Select(item.id))
    val remove: js.Function0[Unit] = () => dispatch(Action.Remove(item.id))
    jsxs("tr", literal(
      className = if props.selected then "danger" else "",
      children = js.Array(
        jsx("td", literal(className = "col-md-1", children = item.id)),
        jsx("td", literal(className = "col-md-4", children = jsx("a", literal(onClick = select, children = item.label)))),
        jsx("td", literal(
          className = "col-md-1",
          children = jsx("a", literal(onClick = remove, children = icon("glyphicon glyphicon-remove")))
        )),
        jsx("td", literal(className = "col-md-6"))
      )
    )),
  (prev, next) => prev.selected == next.selected && (prev.item eq next.item)
)

val Button: Component[ButtonProps] = props =>
  jsx("div", literal(
    className = "col-sm-6 smallpad",
    children = jsx("button", literal(
      `type` = "button",
      className = "btn btn-primary btn-block",
      id = props.id,
      onClick = props.cb,
      children = props.title
    ))
  ))

val Jumbotron: Component[JumbotronProps] = React.memo(
  props =>
    val dispatch = props.dispatch
    def button(id: String, title: String, action: Action) =
      val cb: js.Function0[Unit] = () => dispatch(action)
      jsx(Button, literal(id = id, title = title, cb = cb).asInstanceOf[ButtonProps])
    jsx("div", literal(
      className = "jumbotron",
      children = jsxs("div", literal(
        className = "row",
        children = js.Array(
          jsx("div", literal(className = "col-md-6", children = jsx("h1", literal(children = "React Hooks keyed")))),
          jsx("div", literal(
            className = "col-md-6",
            children = jsxs("div", literal(
              className = "row",
              children = js.Array(
                button("run", "Create 1,000 rows", Action.Run),
                button("runlots", "Create 10,000 rows", Action.RunLots),
                button("add", "Append 1,000 rows", Action.Add),
                button("update", "Update every 10th row", Action.Update),
                button("clear", "Clear", Action.Clear),
                button("swaprows", "Swap Rows", Action.SwapRows)
              )
            ))
          ))
        )
      ))
    )),
  (_, _) => true
)

private val store: js.Function2[State, Action, State] = (state, action) => reducer(state, action)

val Main: Component[js.Object] = _ =>
  val hook = React.useReducer(store, initialState)
  val state = hook._1
  val dispatch = hook._2
  val selected = state.selected
  jsxs("div", literal(
    className = "container",
    children = js.Array(
      jsx(Jumbotron, literal(dispatch = dispatch).asInstanceOf[JumbotronProps]),
      jsx("table", literal(
        className = "table table-hover table-striped test-data",
        children = jsx("tbody", literal(children = state.data.map { item =>
          val props = literal(item = item.asInstanceOf[js.Any], selected = selected == item.id, dispatch = dispatch)
          jsx(RowView, props.asInstanceOf[RowProps], item.id)
        }))
      )),
      icon("preloadicon glyphicon glyphicon-remove")
    )
  ))

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] =
  reset(input.seed + input.salt, 1 + input.salt, input.rows)
  val pick = Mulberry32(input.seed)
  val host = Document.createElement("div")
  Document.body.appendChild(host)
  val root = ReactDOMClient.createRoot(host)
  def click(node: Node): Unit = ReactDOM.flushSync(() => node.click())
  try
    ReactDOM.flushSync(() => root.render(jsx(Main, js.Object())))
    val out = js.Array[js.Any]()
    if input.detail then out.push(host.innerHTML)
    val body = host.querySelector("tbody")
    var repeat = 0
    while repeat < input.repeat do
      input.script.foreach { op =>
        if op == "select" || op == "remove" then
          val count = body.childElementCount
          if count > 0 then
            val row = body.children.item((pick.next() * count).toInt)
            click(row.querySelectorAll("a").item(if op == "select" then 0 else 1))
        else click(host.querySelector("#" + op))
        val count = body.childElementCount
        def text(index: Int): String = body.children.item(index).textContent
        out.push(
          if count == 0 then js.Array[js.Any](0)
          else js.Array[js.Any](count, text(0), text(count / 2), text(count - 1), body.querySelectorAll(".danger").length)
        )
        if input.detail then out.push(host.innerHTML)
      }
      repeat += 1
    out
  finally
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
