// The React 19 facades the port uses.
package virtual

import scala.scalajs.js
import scala.scalajs.js.annotation.JSImport

type Element = js.Any
type Component[P] = js.Function1[P, Element]

trait Ref[A] extends js.Object:
  var current: A

@js.native
@JSImport("react", JSImport.Namespace)
object React extends js.Object:
  def useReducer(reducer: js.Function1[Int, Int], initial: Int): js.Tuple2[Int, js.Function0[Unit]] = js.native
  def useState[S](initial: js.Function0[S]): js.Tuple2[S, js.Function1[js.Function1[S, S], Unit]] = js.native
  def useRef[A](initial: A): Ref[A] = js.native
  def useLayoutEffect(effect: js.Function0[js.UndefOr[js.Function0[Unit]]]): Unit = js.native
  def useLayoutEffect(effect: js.Function0[js.UndefOr[js.Function0[Unit]]], deps: js.Array[?]): Unit = js.native

@js.native
@JSImport("react/jsx-runtime", JSImport.Namespace)
object JsxRuntime extends js.Object:
  def jsx[P](kind: Component[P], props: P): Element = js.native
  def jsx(kind: String, props: js.Object): Element = js.native
  def jsx(kind: String, props: js.Object, key: Int): Element = js.native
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
