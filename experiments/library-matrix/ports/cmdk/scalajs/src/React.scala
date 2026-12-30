package cmdk

import scala.scalajs.js
import scala.scalajs.js.annotation.JSImport
import scala.scalajs.js.JSConverters.*

/** What a component renders: an element, a text, a list or null. */
type Node = js.Any
type Update[A] = (A => A) => Unit
type Cleanup = () => Unit

trait Ref[A] extends js.Object:
  var current: A

@js.native
trait Context[A] extends js.Object:
  val Provider: js.Any = js.native

@js.native
trait Root extends js.Object:
  def render(node: Node): Unit = js.native
  def unmount(): Unit = js.native

/** An effect returns a cleanup function or undefined. */
private type NativeEffect = js.Function0[js.UndefOr[js.Function0[Unit]]]

/** The React 19 facades the port uses. */
@js.native
@JSImport("react", JSImport.Namespace)
private object NativeReact extends js.Object:
  def createContext[A](): Context[A] = js.native
  def useContext[A](context: Context[A]): js.UndefOr[A] = js.native
  def useEffect(effect: NativeEffect, deps: js.Array[Any]): Unit = js.native
  def useId(): String = js.native
  def useLayoutEffect(effect: NativeEffect, deps: js.Array[Any] = js.native): Unit = js.native
  def useMemo[A](compute: js.Function0[A], deps: js.Array[Any]): A = js.native
  def useRef[A](initial: A): Ref[A] = js.native
  def useState[A](initial: js.Function0[A]): js.Tuple2[A, js.Function1[js.Function1[A, A], Unit]] = js.native
  def useSyncExternalStore[A](
      subscribe: js.Function1[js.Function0[Unit], js.Function0[Unit]],
      snapshot: js.Function0[A],
      serverSnapshot: js.Function0[A]
  ): A = js.native

@js.native
@JSImport("react/jsx-runtime", JSImport.Namespace)
private object JsxRuntime extends js.Object:
  val Fragment: js.Any = js.native
  def jsx(kind: js.Any, props: js.Object): js.Object = js.native
  def jsx(kind: js.Any, props: js.Object, key: String): js.Object = js.native
  def jsxs(kind: js.Any, props: js.Object): js.Object = js.native

@js.native
@JSImport("react-dom", JSImport.Namespace)
private object ReactDOM extends js.Object:
  def flushSync(action: js.Function0[Unit]): Unit = js.native

@js.native
@JSImport("react-dom/client", JSImport.Namespace)
private object ReactDOMClient extends js.Object:
  def createRoot(container: dom.Element): Root = js.native

/** A component whose props are a [[P]]. Applying it makes an element. */
final class Component[P](render: P => Node):
  private val kind: js.Function1[Component.Boxed[P], Node] = boxed => render(boxed.value)

  def apply(props: P): Node = JsxRuntime.jsx(kind, Component.Boxed(props))
  def apply(props: P, key: String): Node = JsxRuntime.jsx(kind, Component.Boxed(props), key)

object Component:
  final class Boxed[P](val value: P) extends js.Object

/** React with Scala's functions and options. */
object React:
  def element(kind: js.Any, props: js.Object): Node = JsxRuntime.jsx(kind, props)
  def elements(kind: js.Any, props: js.Object): Node = JsxRuntime.jsxs(kind, props)
  def fragment(children: Node*): Node =
    JsxRuntime.jsxs(JsxRuntime.Fragment, js.Dynamic.literal(children = children.toJSArray))

  def createRoot(container: dom.Element): Root = ReactDOMClient.createRoot(container)
  def flushSync(action: => Unit): Unit = ReactDOM.flushSync(() => action)

  /** A context without a default value. */
  def createContext[A](): Context[A] = NativeReact.createContext()
  def useContext[A](context: Context[A]): Option[A] = NativeReact.useContext(context).toOption
  def provide[A](context: Context[A], value: A, children: Node): Node =
    element(context.Provider, js.Dynamic.literal(value = value.asInstanceOf[js.Any], children = children))

  def useId(): String = NativeReact.useId()
  def useRef[A](initial: A): Ref[A] = NativeReact.useRef(initial)
  def useElementRef(): Ref[dom.Element | Null] = NativeReact.useRef(null)

  def useState[A](initial: => A): (A, Update[A]) =
    val pair = NativeReact.useState(() => initial)
    (pair._1, update => pair._2(update))

  def useMemo[A](deps: Any*)(compute: => A): A = NativeReact.useMemo(() => compute, deps.toJSArray)

  private def native(effect: () => Option[Cleanup]): NativeEffect =
    () => effect().map(cleanup => cleanup: js.Function0[Unit]).orUndefined

  def useEffect(deps: Any*)(effect: => Option[Cleanup]): Unit =
    NativeReact.useEffect(native(() => effect), deps.toJSArray)

  def useLayoutEffect(deps: Any*)(effect: => Option[Cleanup]): Unit =
    NativeReact.useLayoutEffect(native(() => effect), deps.toJSArray)

  /** An effect that runs after every render. */
  def useLayoutEffectAlways(effect: => Unit): Unit =
    NativeReact.useLayoutEffect(native(() => { effect; None }))

  def useSyncExternalStore[A](
      subscribe: js.Function1[js.Function0[Unit], js.Function0[Unit]],
      snapshot: () => A
  ): A = NativeReact.useSyncExternalStore(subscribe, snapshot, snapshot)
