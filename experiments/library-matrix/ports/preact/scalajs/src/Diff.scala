// diff/index.js
package preact

import scala.collection.mutable.ArrayBuffer
import scala.util.control.NonFatal

/** What is left to do once the whole tree is in place. */
final class Commit:
  private final class RefUpdate(val ref: Ref, val dom: Option[DomNode], val vnode: VNode)

  private val components = ArrayBuffer.empty[Component[?, ?]]
  private val refs = ArrayBuffer.empty[RefUpdate]

  def size: Int = components.size
  def truncate(size: Int): Unit = components.takeInPlace(size)
  def add(component: Component[?, ?]): Unit = if component.renderCallbacks.nonEmpty then components += component
  def addRef(vnode: VNode): Unit = refs ++= vnode.ref.map(RefUpdate(_, vnode.dom, vnode))

  def run(root: VNode): Unit =
    refs.foreach(update => applyRef(update.ref, update.dom, update.vnode))
    Options.commit.foreach(_(root, components))
    for component <- components do
      try
        val callbacks = component.renderCallbacks
        component.renderCallbacks = ArrayBuffer.empty
        callbacks.foreach:
          case call: Call => call.run()
          case _ =>
      catch case NonFatal(error) => Options.catchError(error, component.vnode.flatMap(_.parent))

/** Returns the DOM node after those of the vnode, where its next sibling belongs. */
def diff(
    parentDom: DomNode, vnode: VNode, old: Option[VNode], context: ContextMap, namespace: Namespace, commit: Commit,
    oldDom: Option[DomNode]): Option[DomNode] =
  Options.diff.foreach(_(vnode))
  val next = vnode.kind match
    case kind: ComponentElement[?] =>
      val commitSize = commit.size
      try diffComponent(kind, parentDom, vnode, old, context, namespace, commit, oldDom)
      catch case NonFatal(error) =>
        commit.truncate(commitSize)
        recover(vnode, old)
        Options.catchError(error, vnode.parent)
        oldDom
    case kind: TextNode =>
      vnode.dom = Some(diffText(kind, parentDom, old))
      vnode.dom
    case kind: Element =>
      vnode.dom = Some(diffElement(kind, parentDom, vnode, old, context, namespace, commit))
      vnode.dom
  Options.diffed.foreach(_(vnode))
  next

private def diffComponent[P](
    kind: ComponentElement[P], parentDom: DomNode, vnode: VNode, old: Option[VNode], context: ContextMap,
    namespace: Namespace, commit: Commit, oldDom: Option[DomNode]): Option[DomNode] =
  // A matched vnode has the same type, so its component takes the same props.
  val existing = old.flatMap(_.component).map(_.asInstanceOf[Component[P, ?]])
  val component = existing.getOrElse:
    val created = kind.component.create(kind.props)
    created.globalContext = context
    created
  vnode.component = Some(component)
  if component.hasPendingError then component.isProcessingException = true
  component.vnode = Some(vnode)

  val skipped = old.filter: old =>
    existing.isDefined && {
      vnode.original == old.original && !component.isDirty ||
      !component.isForced && !component.allowsUpdate(kind.props)
    }
  skipped match
    case Some(old) =>
      if vnode.original != old.original then
        component.props = kind.props
        component.applyState()
        component.isDirty = false
      vnode.dom = old.dom
      vnode.adopt(old.children)
      component.flushStateCallbacks()
      commit.add(component)
      old.domSibling
    case None =>
      if existing.isEmpty then component.queueDidMount() else component.queueDidUpdate()
      component.context = context
      component.props = kind.props
      component.parentDom = Some(parentDom)
      component.isForced = false
      val rendered = renderUntilClean(component, vnode)
      component.flushStateCallbacks()
      component.applyState()

      val childContext = component match
        case provider: ContextProvider[?] => context.updated(provider.source, provider)
        case _ => context
      val next = diffChildren(parentDom, unwrapped(rendered), vnode, old, childContext, namespace, commit, oldDom)
      commit.add(component)
      if component.isProcessingException then
        component.isProcessingException = false
        component.hasPendingError = false
      next

/** Repeats a render that set the state of its own component. */
private def renderUntilClean(component: Component[?, ?], vnode: VNode): Child =
  def attempt(remaining: Int): Child =
    component.isDirty = false
    Options.render.foreach(_(vnode))
    component.applyState()
    val rendered = component.render()
    if component.isDirty && remaining > 1 then attempt(remaining - 1) else rendered
  attempt(component.maxRenders)

/** The children of an unkeyed fragment at the root of a component. */
private def unwrapped(rendered: Child): Child = rendered match
  case vnode: VNode if vnode.key.isEmpty => vnode.kind match
    case fragment: FragmentElement => fragment.children
    case _ => vnode
  case _ => rendered

/** After an error the vnode keeps the old DOM and children, and renders in full the next time. */
private def recover(vnode: VNode, old: Option[VNode]): Unit =
  vnode.original = 0
  vnode.dom = old.flatMap(_.dom)
  vnode.adopt(vnode.children.orElse(old.flatMap(_.children)).orElse(Some(Array.empty)))
  markAsForced(vnode)
  for component <- old.flatMap(_.component) if !component.vnode.contains(vnode) do
    vnode.component = Some(component)
    component.vnode = Some(vnode)

private def markAsForced(vnode: VNode): Unit =
  vnode.component.foreach(_.isForced = true)
  for case Some(child) <- vnode.siblings do markAsForced(child)

private def diffText(kind: TextNode, parentDom: DomNode, old: Option[VNode]): DomNode = old.flatMap(_.dom) match
  case None => parentDom.createText(kind.text)
  case Some(dom) =>
    // Preact takes an empty old text for a missing one and writes the new text again.
    val isUnchanged = old.map(_.kind).exists:
      case oldKind: TextNode => oldKind.text == kind.text && oldKind.text.nonEmpty
      case _ => false
    if !isUnchanged then dom.data = kind.text
    dom

private def diffElement(
    kind: Element, parentDom: DomNode, vnode: VNode, old: Option[VNode], context: ContextMap,
    parentNamespace: Namespace, commit: Commit): DomNode =
  val namespace = if kind.tag == "svg" then Namespace.Svg else parentNamespace
  val dom = old.flatMap(_.dom).getOrElse(parentDom.createElement(namespace, kind.tag))
  val oldAttributes = old.map(_.kind) match
    case Some(element: Element) => element.attributes
    case _ => Nil
  for Attribute(name, value) <- oldAttributes if !kind.attributes.exists(_.name == name) do
    Props.set(dom, name, None, value, namespace)

  var inputValue: Option[Value] = None
  var checked: Option[Value] = None
  kind.attributes.foreach:
    case Attribute("value", value) => inputValue = value
    case Attribute("checked", value) => checked = value
    case Attribute(name, value) =>
      val oldAttribute = oldAttributes.find(_.name == name)
      if !oldAttribute.exists(_.value == value) then
        Props.set(dom, name, value, oldAttribute.flatMap(_.value), namespace)

  val firstOldDom = old.filter(_.children.isDefined).flatMap(_.firstDom(0))
  diffChildren(dom, kind.children, vnode, old, context, namespace, commit, firstOldDom)

  // The user may have changed these since the last render.
  inputValue match
    case Some(Value.Text(text)) if text != dom.value => Props.set(dom, "value", inputValue, None, namespace)
    case _ =>
  checked match
    case Some(Value.Flag(flag)) if flag != dom.checked => Props.set(dom, "checked", checked, None, namespace)
    case _ =>
  dom

/** Attaches a ref to `dom`, or detaches it from the element of its old `owner`. */
def applyRef(ref: Ref, dom: Option[DomNode], vnode: VNode, owner: Option[VNode] = None): Unit =
  try
    (ref, dom) match
      case (Ref.Object(target), _) => target.current = dom
      case (Ref.Callback(attach), Some(node)) => node.stateOrNew.attachment = Some(Attachment(attach(dom)))
      case (Ref.Callback(attach), None) =>
        for
          node <- owner.flatMap(_.dom)
          state <- node.state.toOption
          attachment <- state.attachment
        do
          state.attachment = None
          attachment.cleanup.fold(attach(None))(_())
  catch case NonFatal(error) => Options.catchError(error, vnode.parent)

/** Errors go to the components above `parent`; the DOM stays where an ancestor has removed its own. */
def unmount(vnode: VNode, parent: VNode, skipRemove: Boolean = false): Unit =
  Options.unmount.foreach(_(vnode))
  vnode.ref.foreach:
    case Ref.Object(target) if target.current.isDefined && target.current != vnode.dom =>
    case ref => applyRef(ref, None, parent, Some(vnode))
  for component <- vnode.component do
    try component.willUnmount.foreach(_())
    catch case NonFatal(error) => Options.catchError(error, parent.parent)
    component.parentDom = None
  for case Some(child) <- vnode.siblings do unmount(child, parent, vnode.isDom || skipRemove)
  if !skipRemove then vnode.dom.filter(_.isAttached).foreach(_.remove())
  vnode.dom = None
  vnode.component = None
  vnode.parent = None
