package cmdk

import scala.collection.mutable
import scala.scalajs.js
import scala.scalajs.js.URIUtils.encodeURIComponent

final case class MenuOptions(
    /** The selected value, if the application controls it. */
    value: Option[String],
    onValueChange: String => Unit,
    filter: Menu.Filter,
    shouldFilter: Boolean,
    loop: Boolean,
    disablePointerSelection: Boolean,
    vimBindings: Boolean
)

final case class MenuIds(list: String, label: String, input: String)

final class MenuState(var value: Option[String]):
  var search = ""
  var selectedItemId: Option[String] = None
  var count = 0

  /** Scores by item. */
  val scores = mutable.HashMap.empty[String, Double]

  /** The groups with a visible item. */
  var groups = mutable.HashSet.empty[String]

/** The state of a command menu, its scheduled work and the selection in the DOM. */
final class Menu(var options: MenuOptions, val ids: MenuIds, reschedule: () => Unit):
  import Menu.*

  val state = MenuState(Some(options.value.getOrElse("")))
  var list: Option[dom.Element] = None
  private val items = mutable.HashSet.empty[String]
  private val groups = mutable.HashMap.empty[String, mutable.HashSet[String]]
  private val texts = mutable.HashMap.empty[String, ItemText]
  private val listeners = mutable.LinkedHashSet.empty[js.Function0[Unit]]
  private val tasks = mutable.HashMap.empty[Task, () => Unit]
  private val taskOrder = mutable.Queue.empty[Task]

  // The store

  /** One function per menu, so that React subscribes once. */
  val subscribe: js.Function1[js.Function0[Unit], js.Function0[Unit]] = listener =>
    listeners += listener
    () => listeners -= listener

  def emit(): Unit = listeners.foreach(_())

  def setSearch(search: String): Unit =
    if state.search != search then
      state.search = search
      filterItems()
      sort()
      schedule(Task.SelectFirst)(selectFirstItem())
      emit()

  def setValue(value: Option[String], scroll: Boolean = true): Unit =
    if state.value != value then
      state.value = value
      focusInput()
      schedule(Task.ReportSelected) {
        state.selectedItemId = selected.map(_.id)
        emit()
      }
      if scroll then schedule(Task.ScrollToSelected)(scrollToSelected())
      if options.value.isDefined then options.onValueChange(value.getOrElse("")) else emit()

  private def focusInput(): Unit =
    for
      active <- dom.activeElement
      if active.hasAttribute("cmdk-input") || active.hasAttribute("cmdk-root")
      target <- dom.elementById(ids.input).orElse(dom.elementById(ids.list))
    do target.focus()

  // Scheduled work

  private def schedule(task: Task)(run: => Unit): Unit =
    if !tasks.contains(task) then taskOrder += task
    tasks(task) = () => run
    reschedule()

  def scheduleFirstScroll(): Unit = schedule(Task.ScrollOnMount)(scrollToSelected())

  /** Also runs the tasks that a task adds. One that takes the place of a finished task is lost. */
  def runTasks(): Unit =
    while taskOrder.nonEmpty do tasks(taskOrder.dequeue())()
    tasks.clear()

  // Items and groups

  def setText(id: String, value: Option[String], keywords: Seq[String]): Unit =
    for text <- value if !texts.get(id).exists(_.value == text) do
      texts(id) = ItemText(text, keywords)
      state.scores(id) = score(text, keywords)
      schedule(Task.SortRescored) {
        sort()
        emit()
      }

  /** Returns the function that removes the item. */
  def addItem(id: String, group: Option[String]): () => Unit =
    items += id
    for group <- group do groups.getOrElseUpdate(group, mutable.HashSet.empty) += id
    schedule(Task.AddItems) {
      filterItems()
      sort()
      if state.value.forall(_.isEmpty) then selectFirstItem()
      emit()
    }
    () => removeItem(id)

  private def removeItem(id: String): Unit =
    texts -= id
    items -= id
    state.scores -= id
    val item = selected
    schedule(Task.RemoveItem) {
      filterItems()
      if item.exists(_.id == id) then selectFirstItem()
      emit()
    }

  /** Returns the function that removes the group. */
  def addGroup(id: String): () => Unit =
    groups.getOrElseUpdate(id, mutable.HashSet.empty)
    () =>
      texts -= id
      groups -= id

  // Scores, filtering and order

  private def scoreOf(id: String) = state.scores.getOrElse(id, 0.0)
  def isShown(id: String): Boolean = scoreOf(id) > 0

  private def score(value: String, keywords: Seq[String]) =
    if value.isEmpty then 0.0 else options.filter(value, state.search, keywords)

  private def isIdle = state.search.isEmpty || !options.shouldFilter

  private def filterItems(): Unit =
    if isIdle then state.count = items.size
    else
      state.groups = mutable.HashSet.empty
      var count = 0
      for id <- items do
        val value = texts.get(id).fold("")(_.value)
        val keywords = texts.get(id).fold(Seq.empty)(_.keywords)
        val rank = score(value, keywords)
        state.scores(id) = rank
        if rank > 0 then count += 1
      for (id, members) <- groups if members.exists(isShown) do state.groups += id
      state.count = count

  /** Moves the items into the order of their scores, and the groups into that of their best items. */
  private def sort(): Unit =
    for list <- list if !isIdle do
      val best = state.groups.toVector.map: id =>
        id -> groups.get(id).fold(0.0)(_.foldLeft(0.0)((best, item) => math.max(scoreOf(item), best)))

      for item <- validItems.sortBy(item => scoreOf(item.attribute("id").getOrElse("")))(using descending) do
        val parent = item.nearest(GroupItems).getOrElse(list)
        val child = if item.parentElement == parent then Some(item) else item.nearest(s"$GroupItems > *")
        child.foreach(parent.appendChild)

      for (id, _) <- best.sortBy(_._2)(using descending) do
        for
          element <- list.query(s"""$Group[$ValueAttribute="${encodeURIComponent(id)}"]""")
          parent <- element.parent
        do parent.appendChild(element)

  // The selection

  private def selected: Option[dom.Element] = list.flatMap(_.query(SelectedItem))
  private def validItems: Vector[dom.Element] = list.fold(Vector.empty)(_.queryAll(ValidItem))

  private def selectFirstItem(): Unit =
    val first = validItems.find(!_.attribute("aria-disabled").contains("true"))
    setValue(first.flatMap(valueOf).filter(_.nonEmpty))

  private def scrollToSelected(): Unit =
    for item <- selected do
      if item.parent.exists(_.firstChild == item) then
        // The first item of a group: the heading should be in view too.
        item.nearest(Group).flatMap(_.query(GroupHeading)).foreach(_.scrollToNearest())
      item.scrollToNearest()

  private def select(item: Option[dom.Element]): Unit = item.foreach(item => setValue(valueOf(item)))

  /** Counts the items and then queries them again, as cmdk does. */
  private def selectEnd(direction: Direction): Unit =
    val index = if direction == Direction.Next then validItems.size - 1 else 0
    select(validItems.lift(index))

  private def selectBeside(direction: Direction): Unit =
    val current = selected
    val items = validItems
    val index = items.indexWhere(current.contains) + (if direction == Direction.Next then 1 else -1)
    select(
      if options.loop && index < 0 then items.lastOption
      else if options.loop && index == items.size then items.headOption
      else items.lift(index)
    )

  private def selectInNextGroup(direction: Direction): Unit =
    val groups = Iterator.unfold(selected.flatMap(_.nearest(Group))): group =>
      group.flatMap(siblingGroup(_, direction)).map(next => (next, Some(next)))
    groups.flatMap(_.query(ValidItem)).nextOption() match
      case None => selectBeside(direction)
      case item => select(item)

  private def move(event: dom.KeyEvent, direction: Direction): Unit =
    event.preventDefault()
    if event.metaKey then selectEnd(direction)
    else if event.altKey then selectInNextGroup(direction)
    else selectBeside(direction)

  def onKeyDown(event: dom.KeyEvent): Unit =
    val isComposing = event.nativeEvent.isComposing || event.keyCode == 229
    if !event.defaultPrevented && !isComposing then
      val isVimKey = options.vimBindings && event.ctrlKey
      event.key match
        case "ArrowDown" => move(event, Direction.Next)
        case "n" | "j" if isVimKey => move(event, Direction.Next)
        case "ArrowUp" => move(event, Direction.Previous)
        case "p" | "k" if isVimKey => move(event, Direction.Previous)
        case "Home" =>
          event.preventDefault()
          selectEnd(Direction.Previous)
        case "End" =>
          event.preventDefault()
          selectEnd(Direction.Next)
        case "Enter" =>
          event.preventDefault()
          selected.foreach(_.dispatchEvent(dom.Event(SelectEvent)))
        case _ => ()

object Menu:
  /** Rates a value and its keywords for a search. Zero hides the item. */
  type Filter = (value: String, search: String, keywords: Seq[String]) => Double

  private val Group = """[cmdk-group=""]"""
  private val GroupItems = """[cmdk-group-items=""]"""
  private val GroupHeading = """[cmdk-group-heading=""]"""
  private val Item = """[cmdk-item=""]"""
  private val SelectedItem = s"""$Item[aria-selected="true"]"""
  private val ValidItem = s"""$Item:not([aria-disabled="true"])"""
  val SelectEvent = "cmdk-item-select"
  val ValueAttribute = "data-value"

  private val descending = Ordering.Double.TotalOrdering.reverse

  private final case class ItemText(value: String, keywords: Seq[String])

  /** Work for the next layout effect. There is one task of each kind at most. */
  private enum Task:
    case SelectFirst, SortRescored, AddItems, RemoveItem, ScrollToSelected, ScrollOnMount, ReportSelected

  private enum Direction:
    case Next, Previous

  def valueOf(element: dom.Element): Option[String] = element.attribute(ValueAttribute)

  private def siblingGroup(group: dom.Element, direction: Direction): Option[dom.Element] =
    def step(element: dom.Element) =
      Option(if direction == Direction.Next then element.nextElementSibling else element.previousElementSibling).map(_.nn)
    Iterator.unfold(step(group))(_.map(sibling => (sibling, step(sibling)))).find(_.matches(Group))
