// create-element.js and the types of internal.d.ts.
package preact

import scala.collection.immutable.ListMap
import scala.scalajs.js

type Handler = Event => Unit
type Cleanup = () => Unit

enum Key:
  case Id(id: Int)
  case Name(name: String)

/** Styles are compared by identity, as Preact compares objects. */
final class Style(val properties: ListMap[String, Option[String]])

object Style:
  def apply(properties: (String, Option[String])*): Style = new Style(ListMap(properties*))

enum Value:
  case Text(text: String)
  case Number(number: Int)
  case Flag(flag: Boolean)
  case Styles(style: Style)
  case Listener(handler: Handler)

final class RefObject[A](var current: A)

enum Ref:
  case Object(target: RefObject[Option[DomNode]])
  case Callback(attach: Option[DomNode] => Option[Cleanup])

final case class Attribute(name: String, value: Option[Value])

extension (name: String)
  def :=(value: String): Attribute = Attribute(name, Some(Value.Text(value)))
  def :=(value: Int): Attribute = Attribute(name, Some(Value.Number(value)))
  def :=(value: Boolean): Attribute = Attribute(name, Some(Value.Flag(value)))
  def :=(value: Style): Attribute = Attribute(name, Some(Value.Styles(value)))
  def :=(value: Option[String]): Attribute = Attribute(name, value.map(Value.Text(_)))

def on(name: String)(handler: Handler): Attribute = Attribute(name, Some(Value.Listener(handler)))

/** What components render. */
sealed trait Child

object Child:
  case object Hole extends Child
  final case class Text(text: String) extends Child
  final case class Many(items: Seq[Child]) extends Child

  given Conversion[String, Child] = Text(_)
  given Conversion[Seq[Child], Child] = Many(_)

sealed trait Kind
final class TextNode(val text: String) extends Kind
final class Element(val tag: String, val attributes: Seq[Attribute], val children: Child) extends Kind
sealed class ComponentElement[P](val component: ComponentType[P], val props: P) extends Kind
final class FragmentElement(val children: Child) extends ComponentElement[Child](Fragment, children)

/** Copies of one vnode share its `original`, which is 0 after a failed diff. */
final class VNode(val kind: Kind, val key: Option[Key], val ref: Option[Ref], var original: Int) extends Child:
  var children: Option[Array[Option[VNode]]] = None
  var parent: Option[VNode] = None
  var depth = 0
  var dom: Option[DomNode] = None
  var component: Option[Component[?, ?]] = None

  /** The position among the siblings; while they are being matched, that of the old vnode. */
  var index = -1
  var needsInsertion = false
  var isMatched = false
  var isLisCandidate = false

  def isDom: Boolean = kind match
    case _: ComponentElement[?] => false
    case _ => true

  /** The next version of the vnode, for a component that renders on its own. */
  def next: VNode =
    val vnode = VNode(kind, key, ref, original + 1)
    vnode.children = children
    vnode.parent = parent
    vnode.depth = depth
    vnode.dom = dom
    vnode.component = component
    vnode.index = index
    vnode.isMatched = isMatched
    vnode

  /** A copy for a vnode that is already in use, with its own DOM and component. */
  def duplicate: VNode = if original == 0 then VNode.create(kind, key, ref) else VNode(kind, key, ref, original)

object VNode:
  private var lastId = 0

  def create(kind: Kind, key: Option[Key] = None, ref: Option[Ref] = None): VNode =
    lastId += 1
    val vnode = VNode(kind, key, ref, lastId)
    Options.vnode.foreach(_(vnode))
    vnode

/** createElement for an element: keeps the key and the ref apart from its attributes. */
def h(tag: String, modifiers: (Attribute | Key | Ref)*)(children: Child*): VNode =
  val attributes = modifiers.collect { case attribute: Attribute => attribute }
  val key = modifiers.collectFirst { case key: Key => key }
  val ref = modifiers.collectFirst { case ref: Ref => ref }
  VNode.create(Element(tag, attributes, only(children)), key, ref)

def fragment(key: Option[Key])(children: Child*): VNode = VNode.create(FragmentElement(only(children)), key)

/** A single child stands for itself, as in Preact's `props.children`. */
private def only(children: Seq[Child]): Child = children match
  case Seq() => Child.Hole
  case Seq(child) => child
  case _ => Child.Many(children)
