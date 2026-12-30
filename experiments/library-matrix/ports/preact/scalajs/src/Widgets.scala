// The stateful tree around the table: hooks, context, a form, reordered fragments and errors.
package preact

import scala.collection.mutable.ArrayBuffer
import scala.language.implicitConversions

/** What effects, lifecycles and refs report to the driver. */
object Journal:
  val entries = ArrayBuffer.empty[String]
  def record(entry: String): Unit = entries += entry

import Journal.record

val Theme = Context("light")

final class BranchProps(val path: String, val depth: Int, val breadth: Int)

val Branch: ComponentType[BranchProps] = component: props =>
  import props.{breadth, depth, path}
  val theme = useContext(Theme)
  val (isOpen, setOpen) = useState(depth > 1)
  val (count, add) = useReducer[Int, Int](_ + _, 0)
  val button = useRef(Option.empty[DomNode])
  val label = useMemo(path, count)(s"$path/$count")
  val bump = useCallback(depth): (_: Event) =>
    add(1)
    add(depth)
  useLayoutEffect(path, isOpen):
    record(s"${if isOpen then "open" else "shut"} $path")
    Some(() => record(s"toggle $path"))
  useEffect(label):
    button.current.foreach(_.title = label)
    record(s"count $label")
    Some(() => record(s"leave $label"))
  val children =
    if isOpen && depth > 0 then
      Seq.tabulate(breadth)(i => Branch(BranchProps(s"$path.$i", depth - 1, breadth), Some(Key.Id(i))))
    else Nil
  val style = Style(
    "paddingLeft" -> Some(s"${depth * 8}px"),
    "--level" -> Some(depth.toString),
    "color" -> Option.when(isOpen)("green"))
  h("li", "className" := theme, "style" := style)(
    h("button", "type" := "button", "className" := "bump", Ref.Object(button), on("onClick")(bump))(label),
    h("a", "className" := "toggle", "aria-expanded" := isOpen, on("onClick")(_ => setOpen(!_)))(
      if isOpen then "-" else "+"),
    if children.isEmpty then Child.Hole else h("ul")(children))

final class FormProps(val hint: String)
final case class FormState(text: String = "", isChecked: Boolean = false, edits: Int = 0)

final class FormComponent(initialProps: FormProps)
    extends Component[FormProps, FormState](initialProps, FormState()), DidMount, DidUpdate[FormProps, FormState],
      WillUnmount:
  def componentDidMount(): Unit = record("form mounted")

  def componentDidUpdate(oldProps: FormProps, oldState: FormState): Unit =
    record(s"form ${oldProps.hint} ${oldState.edits} > ${props.hint} ${state.edits}")

  def componentWillUnmount(): Unit = record("form unmounted")

  private def onInput(event: Event) =
    setState(_.copy(text = event.target.value + "!"))
    setState(state => state.copy(edits = state.edits + 1))

  private def onChange() =
    setState(state => state.copy(isChecked = !state.isChecked), Some(() => record("checked")))

  def render(): Child =
    val FormState(text, isChecked, edits) = state
    val (style, onClick) =
      if isChecked then ("style" := "color: red", Attribute("onClick", None))
      else
        val blue = Style("color" -> Some("blue"), "fontWeight" -> Some("bold"))
        ("style" := blue, on("onClick")(_ => forceUpdate(() => record("forced"))))
    fragment(None)(
      h("input", "id" := "text", "type" := "text", "placeholder" := props.hint, "value" := text,
        on("onInput")(onInput))(),
      h("input", "id" := "check", "type" := "checkbox", "checked" := isChecked, on("onChange")(_ => onChange()))(),
      h("label", "id" := "force", "tabIndex" := edits, style, onClick)(text),
      if isChecked then
        h("svg", "className" := "mark", "viewBox" := "0 0 8 8")(h("path", "d" := "M1 4l2 2 4-4")())
      else Child.Hole)

val Form = ComponentType(FormComponent(_))

val Ghost = component[Unit](_ => Child.Hole)
private val allGroups = Vector.range(0, 7)

private val trace = Ref.Callback: list =>
  record(if list.isDefined then "list attached" else "list detached")
  None

/** Keyed fragments of zero to three nodes, sampled and reordered by a click. */
val Groups = component[Unit]: _ =>
  val (order, setOrder) = useState(allGroups)
  val mix = on("onClick")(_ => setOrder(_ => Store.sample(allGroups, 2)))
  val groups = order.map: group =>
    fragment(Some(Key.Id(group)))(
      if group % 4 == 1 then Ghost(()) else h("dt")(s"term $group"),
      if group % 3 == 0 then Child.Hole else h("dd")(s"text $group"),
      if group % 2 == 0 then s"($group)" else Child.Hole)
  val rule = Ref.Callback: _ =>
    record(s"rule after ${order.size}")
    Some(() => record(s"no rule after ${order.size}"))
  h("dl", trace)(h("button", "type" := "button", "id" := "mix", mix)("mix"), groups, h("hr", rule)())

final class BoundaryProps(val child: Child)

final class BoundaryComponent(initialProps: BoundaryProps)
    extends Component[BoundaryProps, Option[String]](initialProps, None), DerivesStateFromError[Option[String]],
      DidCatch:
  def getDerivedStateFromError(state: Option[String], error: Throwable): Option[String] = Some(error.getMessage)
  def componentDidCatch(error: Throwable): Unit = record(s"caught ${error.getMessage}")

  def render(): Child = state match
    case None => props.child
    case Some(error) =>
      val retry = on("onClick")(_ => setState(_ => None))
      h("p", "role" := "alert")(error, h("button", "type" := "button", "className" := "retry", retry)("retry"))

val Boundary = ComponentType(BoundaryComponent(_))

enum FuseKind:
  case Render, Layout, Effect

  def id: String = toString.toLowerCase

final class FuseProps(val kind: FuseKind)

/** Throws on its third click: in the render, the layout effect or the effect. */
val Fuse = component[FuseProps]: props =>
  import props.kind
  val (heat, setHeat) = useState(0)
  def blow(at: FuseKind) = if at == kind && heat == 2 then throw Exception(s"${kind.id} fuse")
  blow(FuseKind.Render)
  useLayoutEffect(heat):
    blow(FuseKind.Layout)
    None
  useEffect(heat):
    blow(FuseKind.Effect)
    None
  h("button", "type" := "button", "className" := "fuse", on("onClick")(_ => setHeat(_ + 1)))(s"${kind.id} $heat")
