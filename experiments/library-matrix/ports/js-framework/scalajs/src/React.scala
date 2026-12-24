// The React 19 and DOM facades the port uses.
package jsframework

import scala.scalajs.js
import scala.scalajs.js.annotation.{JSGlobal, JSImport}

type Element = js.Any
type Component[P] = js.Function1[P, Element]

@js.native
@JSImport("react", JSImport.Namespace)
object React extends js.Object:
  def memo[P](component: Component[P], equal: js.Function2[P, P, Boolean]): Component[P] = js.native
  def useReducer[S, A](reducer: js.Function2[S, A, S], initial: S): js.Tuple2[S, js.Function1[A, Unit]] = js.native

@js.native
@JSImport("react/jsx-runtime", JSImport.Namespace)
object JsxRuntime extends js.Object:
  def jsx[P](kind: Component[P], props: P): Element = js.native
  def jsx[P](kind: Component[P], props: P, key: Int): Element = js.native
  def jsx(kind: String, props: js.Object): Element = js.native
  def jsxs(kind: String, props: js.Object): Element = js.native

@js.native
@JSImport("react-dom", JSImport.Namespace)
object ReactDOM extends js.Object:
  def flushSync(f: js.Function0[Unit]): Unit = js.native

@js.native
trait Root extends js.Object:
  def render(element: Element): Unit = js.native
  def unmount(): Unit = js.native

@js.native
@JSImport("react-dom/client", JSImport.Namespace)
object ReactDOMClient extends js.Object:
  def createRoot(container: Node): Root = js.native

@js.native
trait Node extends js.Object:
  val innerHTML: String = js.native
  val textContent: String = js.native
  val children: NodeList = js.native
  val childElementCount: Int = js.native
  def appendChild(node: Node): Unit = js.native
  def remove(): Unit = js.native
  def click(): Unit = js.native
  def querySelector(selector: String): Node = js.native
  def querySelectorAll(selector: String): NodeList = js.native

@js.native
trait NodeList extends js.Object:
  val length: Int = js.native
  def item(index: Int): Node = js.native

@js.native
@JSGlobal("document")
object Document extends js.Object:
  val body: Node = js.native
  def createElement(tag: String): Node = js.native
