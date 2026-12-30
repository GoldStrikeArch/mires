package cmdk

import scala.compiletime.uninitialized
import scala.scalajs.js
import scala.scalajs.js.JSConverters.*

/** What the rows report: renders of item contents, selections and value changes. */
final class Log:
  var rendered = 0
  var selects = 0
  var changes = 0
  var hash = 0

final case class Setup(
    catalog: Catalog,
    log: Log,
    filter: Menu.Filter,
    filtering: Boolean,
    loop: Boolean,
    vim: Boolean,
    keyboardOnly: Boolean,
    pinned: Boolean,
    controlled: Boolean,
    controlledSearch: Boolean
)

/** The state of the latest render, for the user that the program plays. */
final class App:
  var catalog: Catalog = uninitialized
  var setCatalog: Update[Catalog] = uninitialized
  var setFiltering: Update[Boolean] = uninitialized
  var setPulse: Update[Int] = uninitialized

/** The application of program.mjs: a command palette over a catalogue in state. */
object Palette:
  import Hooks.useCommandState

  /** A filter an application might pass instead of command-score: every typed word must occur. */
  def wordFilter(value: String, search: String, keywords: Seq[String]): Double =
    val words = search.toLowerCase.split(' ').filter(_.nonEmpty)
    def matches(text: String) = words.forall(text.toLowerCase.contains(_))
    if matches(value) then 1 else if keywords.exists(matches) then 0.5 else 0

  private val label = Component[(Command, Log)]: (command, log) =>
    log.rendered += 1
    React.fragment(Elements.text("span", command.name), Elements.text("kbd", command.shortcut))

  private val noResults = Component[Unit]: _ =>
    val search = useCommandState(_.search)
    s"No command matches “$search”"

  private val count = Component[Unit]: _ =>
    val count = useCommandState(_.count)
    Elements.text("footer", s"$count commands")

  private def item(onSelect: String => Unit, log: Log)(command: Command): Node =
    import command.{disabled, keywords, name}
    val props = command.kind match
      case CommandKind.TextChild => CommandMenu.ItemProps(None, Vector.empty, disabled, onSelect, name)
      case CommandKind.ExplicitValue =>
        CommandMenu.ItemProps(Some(s"$name "), keywords, disabled, onSelect, label((command, log)))
      case CommandKind.ElementChild => CommandMenu.ItemProps(None, keywords, disabled, onSelect, label((command, log)))
    CommandMenu.item(props, key = command.id)

  private def group(onSelect: String => Unit, log: Log)(group: CommandGroup): Node =
    val heading = group.style match
      case HeadingStyle.Missing => None
      case HeadingStyle.Element => Some(Elements.text("strong", group.title))
      case HeadingStyle.Title => Some(group.title: Node)
    val items = group.commands.map(item(onSelect, log)).toJSArray
    CommandMenu.group(CommandMenu.GroupProps(heading, group.pinned, "group", items), key = group.id)

  private def listChildren(catalog: Catalog, setup: Setup, onSelect: String => Unit): js.Array[Node] =
    val empty = CommandMenu.empty(CommandMenu.EmptyProps("empty", noResults(())), key = "empty")
    val separator = CommandMenu.separator(CommandMenu.SeparatorProps(setup.pinned), key = "separator")
    val items = catalog.loose.map(item(onSelect, setup.log))
    val groups = catalog.groups.map(group(onSelect, setup.log))
    ((empty +: items :+ separator) ++ groups).toJSArray

  final case class Props(setup: Setup, app: App)

  val palette = Component[Props]: props =>
    import props.{app, setup}
    import setup.log
    val (catalog, setCatalog) = React.useState(setup.catalog)
    val (filtering, setFiltering) = React.useState(setup.filtering)
    val (value, setValue) = React.useState("")
    val (search, setSearch) = React.useState("")
    app.catalog = catalog
    app.setCatalog = setCatalog
    app.setFiltering = setFiltering

    val onValueChange = React.useMemo(log): (next: String) =>
      log.changes += 1
      setValue(_ => next)
    val onSearchChange = React.useMemo()((next: String) => setSearch(_ => next))
    val onSelect = React.useMemo(log): (selected: String) =>
      log.selects += 1
      log.hash = Random.hashString(log.hash, selected)
    val list = React.useMemo(catalog, setup, onSelect, log)(listChildren(catalog, setup, onSelect))

    val options = MenuOptions(
      value = Option.when(setup.controlled)(value),
      onValueChange = onValueChange,
      filter = setup.filter,
      shouldFilter = filtering,
      loop = setup.loop,
      disablePointerSelection = setup.keyboardOnly,
      vimBindings = setup.vim
    )
    val input = CommandMenu.InputProps(
      value = Option.when(setup.controlledSearch)(search),
      onValueChange = onSearchChange,
      placeholder = "Type a command",
      autoFocus = true
    )
    val children = js.Array(
      CommandMenu.input(input, key = "input"),
      CommandMenu.list(CommandMenu.ListProps("400px", list), key = "list"),
      count((), key = "count")
    )
    CommandMenu.root(CommandMenu.RootProps("Command palette", "palette", options, children))

  /** An update that takes the ones waiting from passive effects along. */
  val pulse = Component[App]: app =>
    app.setPulse = React.useState(0)._2
    null
