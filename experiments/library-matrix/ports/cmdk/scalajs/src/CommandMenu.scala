package cmdk

import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

/** The parts of a command menu: root, input, list, items, groups, separator and the empty message. */
object CommandMenu:
  import Hooks.*

  final case class RootProps(label: String, className: String, options: MenuOptions, children: Node)

  val root = Component[RootProps]: props =>
    import props.options
    val ids = MenuIds(list = useRadixId(), label = useRadixId(), input = useRadixId())
    val (scheduled, reschedule) = React.useState(Object())
    val created = React.useRef(Option.empty[Menu])
    val menu = created.current.getOrElse(Menu(options, ids, () => reschedule(_ => Object())))
    created.current = Some(menu)

    React.useLayoutEffectAlways(menu.options = options)
    React.useLayoutEffect(scheduled) {
      menu.runTasks()
      None
    }
    React.useLayoutEffect(options.value.orUndefined) {
      for value <- options.value do
        menu.state.value = Some(value.trim)
        menu.emit()
      None
    }
    React.useLayoutEffect() {
      menu.scheduleFirstScroll()
      None
    }

    Elements.root(props.className, menu.onKeyDown(_), props.label, ids):
      React.provide(menuContext, menu, props.children)

  private final case class GroupContext(id: String, forceMount: Boolean)

  private val groupContext: Context[GroupContext] = React.createContext()

  extension (menu: Menu)
    /** Whether every item and group shows, whatever its score is. */
    private def showsAll(state: MenuState, forceMount: Boolean): Boolean =
      forceMount || !menu.options.shouldFilter || state.search.isEmpty

  final case class ItemProps(
      value: Option[String],
      keywords: Vector[String],
      disabled: Boolean,
      onSelect: String => Unit,
      children: Node
  )

  val item = Component[ItemProps]: props =>
    import props.disabled
    val id = useRadixId()
    val element = React.useElementRef()
    val group = React.useContext(groupContext)
    val menu = useMenu()
    val onSelect = useAsRef(props.onSelect)
    val forceMount = group.exists(_.forceMount)

    React.useLayoutEffect(forceMount)(Option.when(!forceMount)(menu.addItem(id, group.map(_.id))))
    val text = props.value.orElse(textOf(props.children))
    val current = useValue(id, element, text, source = element, keywords = props.keywords)

    // Absent while nothing is selected, so that every item renders when the selection comes back.
    val selected =
      useOptionalState(_.value.filter(_.nonEmpty).map(selected => current.current.contains(selected)))
    val render = useCommandState(state => menu.showsAll(state, forceMount) || menu.isShown(id))

    def select(): Unit = menu.setValue(current.current, scroll = false)
    def choose(): Unit =
      select()
      onSelect.current(current.current.getOrElse(""))

    React.useEffect(render, props.onSelect, disabled):
      for target <- Option(element.current).map(_.nn) if !disabled yield
        val listener: js.Function0[Unit] = () => choose()
        target.addEventListener(Menu.SelectEvent, listener)
        () => target.removeEventListener(Menu.SelectEvent, listener)

    if render then
      Elements.item(
        ref = element,
        id = id,
        disabled = disabled,
        selected = selected.contains(true),
        onPointerMove = Option.when(!disabled && !menu.options.disablePointerSelection)(() => select()),
        onClick = Option.when(!disabled)(() => choose())
      )(props.children)
    else null

  final case class GroupProps(heading: Option[Node], forceMount: Boolean, className: String, children: Node)

  val group = Component[GroupProps]: props =>
    import props.{forceMount, heading}
    val id = useRadixId()
    val element = React.useElementRef()
    val headingElement = React.useElementRef()
    val headingId = useRadixId()
    val menu = useMenu()
    val render = useCommandState(state => menu.showsAll(state, forceMount) || state.groups.contains(id))

    React.useLayoutEffect()(Some(menu.addGroup(id)))
    useValue(id, element, heading.flatMap(textOf), source = headingElement)
    val context = React.useMemo(forceMount)(GroupContext(id, forceMount))

    Elements.group(
      ref = element,
      className = props.className,
      hidden = !render,
      heading = heading.map(Elements.groupHeading(headingElement, headingId)(_))
    ):
      Elements.groupItems(labelledBy = heading.map(_ => headingId)):
        React.provide(groupContext, context, props.children)

  final case class SeparatorProps(alwaysRender: Boolean)

  val separator = Component[SeparatorProps]: props =>
    val render = useCommandState(_.search.isEmpty)
    if props.alwaysRender || render then Elements.separator else null

  final case class InputProps(
      value: Option[String],
      onValueChange: String => Unit,
      placeholder: String,
      autoFocus: Boolean
  )

  val input = Component[InputProps]: props =>
    import props.value
    val menu = useMenu()
    val search = useCommandState(_.search)
    val active = useOptionalState(_.selectedItemId)

    React.useEffect(value.orUndefined) {
      value.foreach(menu.setSearch)
      None
    }

    Elements.input(props.autoFocus, props.placeholder, menu.ids, active, value.getOrElse(search)): event =>
      if value.isEmpty then menu.setSearch(event.target.value)
      props.onValueChange(event.target.value)

  /** Publishes the height of `content` as a style property of `wrapper`. */
  private def observeHeight(content: dom.Element, wrapper: dom.Element): Cleanup =
    var frame = Option.empty[Int]
    val observer = dom.ResizeObserver: () =>
      frame = Some(
        dom.window.requestAnimationFrame: () =>
          wrapper.style.setProperty("--cmdk-list-height", f"${content.offsetHeight.toDouble}%.1fpx")
      )
    observer.observe(content)
    () =>
      frame.foreach(dom.window.cancelAnimationFrame)
      observer.unobserve(content)

  final case class ListProps(maxHeight: String, children: Node)

  val list = Component[ListProps]: props =>
    val wrapper = React.useElementRef()
    val height = React.useElementRef()
    val active = useOptionalState(_.selectedItemId)
    val menu = useMenu()

    React.useEffect():
      for
        content <- Option(height.current)
        target <- Option(wrapper.current)
      yield observeHeight(content.nn, target.nn)

    val onRef: js.Function1[dom.Element | Null, Unit] = element =>
      height.current = element
      menu.list = Option(element).map(_.nn)
    Elements.list(wrapper, props.maxHeight, active, menu.ids.list)(Elements.listSizer(onRef)(props.children))

  final case class EmptyProps(className: String, children: Node)

  val empty = Component[EmptyProps]: props =>
    val render = useCommandState(_.count == 0)
    if render then Elements.empty(props.className)(props.children) else null

  /** The text of a child that is text. */
  private def textOf(child: Node): Option[String] = (child: Any) match
    case text: String => Some(text)
    case _ => None
