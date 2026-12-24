// The React 19 and DOM facades the port uses.
package reactflow

import scala.scalajs.js
import scala.scalajs.js.annotation.{JSGlobal, JSImport}

type Element = js.Any
type Component[P] = js.Function1[P, Element]
type Listener = js.Function0[Unit]
type Unsubscribe = js.Function0[Unit]
type Subscribe = js.Function1[Listener, Unsubscribe]

trait Ref[A] extends js.Object:
  var current: A

@js.native
trait Context[A] extends js.Object:
  val Provider: js.Any = js.native

@js.native
@JSImport("react", JSImport.Namespace)
object React extends js.Object:
  def createContext[A](initial: A): Context[A] = js.native
  def memo[P](component: Component[P]): Component[P] = js.native
  def useCallback[F <: js.Function](f: F, deps: js.Array[Any]): F = js.native
  def useContext[A](context: Context[A]): A = js.native
  def useEffect(effect: js.Function0[Unit], deps: js.Array[Any]): Unit = js.native
  def useLayoutEffect(effect: js.Function0[Unsubscribe], deps: js.Array[Any]): Unit = js.native
  def useMemo[A](compute: js.Function0[A], deps: js.Array[Any]): A = js.native
  def useRef[A](initial: A): Ref[A] = js.native
  def useState[S](initial: S): js.Tuple2[S, SetState[S]] = js.native
  def useState[S](initial: js.Function0[S]): js.Tuple2[S, SetState[S]] = js.native
  def useSyncExternalStore[S](subscribe: Subscribe, snapshot: js.Function0[S], server: js.Function0[S]): S = js.native

type SetState[S] = js.Function1[js.Function1[S, S], Unit]

@js.native
@JSImport("react/jsx-runtime", JSImport.Namespace)
object JsxRuntime extends js.Object:
  val Fragment: js.Any = js.native
  def jsx(kind: js.Any, props: js.Object): Element = js.native
  def jsx(kind: js.Any, props: js.Object, key: String): Element = js.native
  def jsxs(kind: js.Any, props: js.Object): Element = js.native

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
  def createRoot(container: DomNode): Root = js.native

@js.native
trait DomNode extends js.Object:
  val innerHTML: String = js.native
  val children: DomNodes = js.native
  val childElementCount: Int = js.native
  val style: DomStyle = js.native
  def appendChild(node: DomNode): Unit = js.native
  def remove(): Unit = js.native
  def getAttribute(name: String): String = js.native
  def querySelector(selector: String): DomNode = js.native
  def dispatchEvent(event: MouseEvent): Boolean = js.native

@js.native
trait DomNodes extends js.Object:
  def item(index: Int): DomNode = js.native

@js.native
trait DomStyle extends js.Object:
  var transform: String = js.native

@js.native
@JSGlobal
class MouseEvent(kind: String, options: js.Object) extends js.Object

@js.native
@JSGlobal("document")
object Document extends js.Object:
  val body: DomNode = js.native
  def createElement(tag: String): DomNode = js.native
