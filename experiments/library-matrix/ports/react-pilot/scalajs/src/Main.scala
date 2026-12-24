// The React pilot (libraries/react-pilot/reference.mjs) in Scala.js.
package pilot

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

import JsxRuntime.{jsx, jsxs}

class ItemProps(val id: Int, val active: Boolean, val select: js.Function1[Int, Unit]) extends js.Object
class AppProps(val count: Int) extends js.Object

trait Input extends js.Object:
  val count: Int
  val clicks: Int

private var effects = 0

val Item: Component[ItemProps] = React.memo { props =>
  val id = props.id
  val select = props.select
  jsxs("li", new js.Object {
    val className = if props.active then "active" else ""
    val onClick: js.Function0[Unit] = () => select(id)
    val children = js.Array[js.Any]("item ", id)
  })
}

val App: Component[AppProps] = props =>
  val count = props.count
  val clicksState = React.useState(0)
  val selectedState = React.useState(-1)
  val clicks = clicksState._1
  val setClicks = clicksState._2
  val selected = selectedState._1
  val setSelected = selectedState._2
  val selectItem = React.useCallback[js.Function1[Int, Unit]](id => setSelected(id), js.Array())
  val button = React.useRef[Node | Null](null)
  React.useEffect(() => {
    effects += 1
    button.current.asInstanceOf[Node].title = s"clicked $clicks"
  }, js.Array(clicks))
  val items = js.Array[js.Any]()
  var id = 0
  while id < count + clicks do
    items.push(jsx(Item, ItemProps(id, id == selected, selectItem), id))
    id += 1
  jsxs("div", new js.Object {
    val children = js.Array(
      jsx("button", new js.Object {
        val ref = button
        val onClick: js.Function0[Unit] = () => setClicks(((n: Int) => n + 1): js.Function1[Int, Int])
        val children = clicks
      }),
      jsx("ul", new js.Object {
        val style = new js.Object { val height = s"${count}px" }
        val children = items
      })
    )
  })

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] =
  effects = 0
  val host = Document.createElement("div")
  Document.body.appendChild(host)
  val root = ReactDOMClient.createRoot(host)
  try
    ReactDOM.flushSync(() => root.render(jsx(App, AppProps(input.count))))
    val out = js.Array[js.Any](host.innerHTML)
    var i = 0
    while i < input.clicks do
      ReactDOM.flushSync(() => host.querySelector("button").click())
      val items = host.querySelectorAll("li")
      val index = i * 7 % items.length
      ReactDOM.flushSync(() => items.item(index).click())
      out.push(js.Array[js.Any](items.length, host.querySelector(".active").textContent))
      i += 1
    out.push(host.innerHTML, effects)
    out
  finally
    ReactDOM.flushSync(() => root.unmount())
    host.remove()
