// The React 19 facades the port uses.
package gridlayout

import scala.scalajs.js
import scala.scalajs.js.annotation.JSImport

@js.native
trait Element extends js.Object:
  val key: String | Null = js.native
  val props: ChildProps = js.native

/** Anything React renders. */
type Children = js.Any
type Component[P] = js.Function1[P, Children]

trait Ref[A] extends js.Object:
  var current: A

/** An effect returns a cleanup function or undefined. */
type Effect = js.Function0[js.UndefOr[js.Function0[Unit]]]
type Deps = js.Array[Any]

@js.native
@JSImport("react", JSImport.Namespace)
object React extends js.Object:
  def cloneElement(element: Element, props: js.Object): Element = js.native
  def createRef[A](): Ref[A] = js.native
  def isValidElement(value: js.Any): Boolean = js.native
  def memo[P](component: Component[P], isSame: js.Function2[P, P, Boolean]): Component[P] = js.native
  def useCallback[F <: js.Function](f: F, deps: Deps): F = js.native
  def useEffect(effect: Effect, deps: Deps): Unit = js.native
  def useLayoutEffect(effect: Effect, deps: Deps = js.native): Unit = js.native
  def useMemo[A](compute: js.Function0[A], deps: Deps): A = js.native
  def useRef[A](initial: A): Ref[A] = js.native
  def useState[S](initial: js.Function0[S]): js.Tuple2[S, SetState[S]] = js.native

  @js.native
  object Children extends js.Object:
    def forEach(children: Children, f: js.Function1[js.Any, Unit]): Unit = js.native
    def map(children: Children, f: js.Function1[js.Any, Children]): Children = js.native
    def only(child: Children): Element = js.native
    def toArray(children: Children): js.Array[js.Any] = js.native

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

/** A Scala value as a property of a JavaScript object. */
def asProp(value: Any): js.Any = value.asInstanceOf[js.Any]

/** A ref that holds the value of the latest render. */
def useLatest[A](value: A): Ref[A] =
  val latest = React.useRef(value)
  latest.current = value
  latest
