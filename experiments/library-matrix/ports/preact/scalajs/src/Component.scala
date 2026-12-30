// component.js and diff/catch-error.js
package preact

import scala.annotation.tailrec
import scala.collection.mutable.ArrayBuffer
import scala.util.{Failure, Success, Try}

/** The constructor of a component, whose identity is its type. */
final class ComponentType[P](val create: P => Component[P, ?]):
  def apply(props: P, key: Option[Key] = None): VNode = VNode.create(ComponentElement(this, props), key)

/** A function component. */
def component[P](render: P => Child): ComponentType[P] = ComponentType(FunctionComponent(_, render))

val Fragment: ComponentType[Child] = component(identity)

/** The lifecycle methods that a component may define. */
trait ShouldUpdate[P, S]:
  def shouldComponentUpdate(nextProps: P, nextState: S): Boolean

trait DidMount:
  def componentDidMount(): Unit

trait DidUpdate[P, S]:
  def componentDidUpdate(oldProps: P, oldState: S): Unit

trait WillUnmount:
  def componentWillUnmount(): Unit

trait DerivesStateFromError[S]:
  def getDerivedStateFromError(state: S, error: Throwable): S

trait DidCatch:
  def componentDidCatch(error: Throwable): Unit

/** Runs after the commit; `EffectHook` is the other kind. */
trait RenderCallback
final class Call(val run: () => Unit) extends RenderCallback

abstract class Component[P, S](var props: P, initialState: S):
  private var current = initialState
  private var pending = initialState
  private var stateCallbacks = ArrayBuffer.empty[() => Unit]
  var context: ContextMap = Map.empty

  /** The context of the first render, from which the component renders on its own. */
  var globalContext: ContextMap = Map.empty
  var vnode: Option[VNode] = None
  var parentDom: Option[DomNode] = None
  var isProcessingException = false
  var hasPendingError = false
  var isForced = false
  var isDirty = true
  var renderCallbacks = ArrayBuffer.empty[RenderCallback]
  var hooks: Option[Hooks] = None

  /** `componentWillUnmount`, which contexts wrap. */
  var willUnmount: Option[() => Unit] = this match
    case self: WillUnmount => Some(() => self.componentWillUnmount())
    case _ => None

  /** How often a render may repeat because it set the state. */
  def maxRenders: Int = 1

  def render(): Child
  def state: S = current

  def setState(update: S => S, callback: Option[() => Unit] = None): Unit =
    pending = update(pending)
    if vnode.isDefined then
      stateCallbacks ++= callback
      RenderQueue.enqueue(this)

  def forceUpdate(callback: () => Unit): Unit =
    if vnode.isDefined then
      isForced = true
      renderCallbacks += Call(callback)
      RenderQueue.enqueue(this)

  def applyState(): Unit = current = pending

  def flushStateCallbacks(): Unit =
    renderCallbacks ++= stateCallbacks.map(Call(_))
    stateCallbacks = ArrayBuffer.empty

  def allowsUpdate(nextProps: P): Boolean = hooks match
    case Some(hooks) if hooks.hasState => hooks.allowsUpdate(!same(props, nextProps))
    case _ => this match
      case self: ShouldUpdate[P, S] @unchecked => self.shouldComponentUpdate(nextProps, pending)
      case _ => true

  def queueDidMount(): Unit = this match
    case self: DidMount => renderCallbacks += Call(() => self.componentDidMount())
    case _ =>

  def queueDidUpdate(): Unit = this match
    case self: DidUpdate[P, S] @unchecked =>
      val (oldProps, oldState) = (props, current)
      renderCallbacks += Call(() => self.componentDidUpdate(oldProps, oldState))
    case _ =>

  /** Offers the error to the component; true when it took it and is going to render again. */
  def handleError(error: Throwable): Boolean =
    isForced = true
    val derives = this match
      case self: DerivesStateFromError[S] @unchecked =>
        setState(self.getDerivedStateFromError(_, error))
        true
      case _ => false
    val catches = this match
      case self: DidCatch =>
        self.componentDidCatch(error)
        true
      case _ => false
    (derives || catches) && isDirty

final class FunctionComponent[P](initialProps: P, body: P => Child) extends Component[P, Unit](initialProps, ()):
  override def maxRenders = 25
  def render(): Child = body(props)

/** Offers the error to the components above; without a taker it goes on to whoever caused the render. */
@tailrec def catchError(error: Throwable, parent: Option[VNode]): Unit = parent match
  case None =>
    RenderQueue.resetCount()
    throw error
  case Some(vnode) =>
    val component = vnode.component.filterNot(_.isProcessingException)
    val current = vnode.component.flatMap(_.vnode).getOrElse(vnode)
    Try(component.exists(_.handleError(error))) match
      case Success(true) => component.foreach(_.hasPendingError = true)
      case Success(false) => catchError(error, current.parent)
      case Failure(next) => catchError(next, current.parent)
