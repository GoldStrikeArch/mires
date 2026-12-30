// create-context.js
package preact

import scala.collection.mutable

type ContextMap = Map[Context[?], ContextProvider[?]]

final class ProviderProps[A](val value: A, val children: Child)

final class Context[A](val default: A):
  private val provider = ComponentType[ProviderProps[A]](ContextProvider(_, this))

  def provide(value: A)(child: Child): VNode = provider(ProviderProps(value, child))

  /** The provider that a component's context holds for this context has its type. */
  def providerIn(context: ContextMap): Option[ContextProvider[A]] =
    context.get(this).map(_.asInstanceOf[ContextProvider[A]])

/** Hands itself to the subtree and forces its subscribers when `value` changes. */
final class ContextProvider[A](initialProps: ProviderProps[A], val source: Context[A])
    extends Component[ProviderProps[A], Unit](initialProps, ()), ShouldUpdate[ProviderProps[A], Unit]:
  private val subscribers = mutable.LinkedHashSet.empty[Component[?, ?]]

  def render(): Child = props.children

  def shouldComponentUpdate(nextProps: ProviderProps[A], nextState: Unit): Boolean =
    if !same(props.value, nextProps.value) then
      for subscriber <- subscribers do
        subscriber.isForced = true
        RenderQueue.enqueue(subscriber)
    true

  def subscribe(component: Component[?, ?]): Unit =
    subscribers += component
    val old = component.willUnmount
    component.willUnmount = Some: () =>
      subscribers -= component
      old.foreach(_())
