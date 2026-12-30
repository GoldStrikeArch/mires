package cmdk

import scala.collection.mutable
import scala.scalajs.js.Dynamic.literal

enum StepOutput:
  case Row(
      op: String,
      typed: String,
      items: Int,
      footer: String,
      selected: Option[String],
      isActive: Boolean,
      isEmpty: Boolean,
      scrollTop: Double,
      rendered: Int,
      selects: Int,
      changes: Int,
      hash: Int
  )
  case Html(html: String)

/** The user of program.mjs, who types, presses keys, clicks and edits the commands through DOM events. */
final class Program private (input: Input):
  import Program.*

  private val random = Random.mulberry32(input.seed)
  private val generator = CatalogGenerator(
    random = Random.mulberry32(input.seed + input.salt),
    distinct = input.distinct,
    disabledShare = input.disabled,
    blank = input.blank,
    pinned = input.pinned
  )
  private val app = App()
  private val log = Log()
  private val host = dom.document.createElement("div")
  host.style.cssText = HostStyle
  dom.document.body.appendChild(host)
  private val root = React.createRoot(host)
  private lazy val box = host.querySelector("[cmdk-input]").nn
  private lazy val list = host.querySelector("[cmdk-list]").nn
  private val output = Vector.newBuilder[StepOutput]
  private var filtering = input.filtering

  /** The characters the user is still going to type. */
  private var target = Vector.empty[String]

  private def play(): Vector[StepOutput] =
    val setup = Setup(
      catalog = generator.newCatalog(input.commands, input.groups),
      log = log,
      filter = if input.filter == "words" then Palette.wordFilter else Score.commandScore,
      filtering = input.filtering,
      loop = input.loop,
      vim = input.vim,
      keyboardOnly = input.keyboardOnly,
      pinned = input.pinned,
      controlled = input.controlled,
      controlledSearch = input.controlledSearch
    )
    act(root.render(React.fragment(Palette.palette(Palette.Props(setup, app)), Palette.pulse(app))))
    look("mount")
    for n <- 0 until input.steps do
      val op = input.script(n % input.script.length)
      step(op)
      look(op)
    output.result()

  private def leave(): Unit =
    React.flushSync(root.unmount())
    host.remove()

  private def act(action: => Unit): Unit =
    React.flushSync(action)
    for _ <- 1 to 2 do React.flushSync(app.setPulse(_ + 1))

  // What the page shows

  private def look(op: String): Unit =
    val items = list.queryAll("[cmdk-item]")
    for n <- items.indices by input.stride do
      log.hash = Random.hashString(Random.mix(log.hash, n), Menu.valueOf(items(n)).getOrElse(""))
    for group <- list.queryAll("[cmdk-group]") do
      val hash = Random.hashString(log.hash, Menu.valueOf(group).getOrElse(""))
      log.hash = Random.mix(hash, if group.hidden then 1 else 0)
    val selected = list.query("""[cmdk-item][aria-selected="true"]""")
    val active = box.attribute("aria-activedescendant")
    output += StepOutput.Row(
      op = op,
      typed = box.value,
      items = items.size,
      footer = host.querySelector("footer").nn.textContent,
      selected = selected.flatMap(Menu.valueOf),
      isActive = active.isDefined && active == selected.map(_.id),
      isEmpty = list.query("[cmdk-empty]").isDefined,
      scrollTop = math.floor(list.scrollTop + 0.5),
      rendered = log.rendered,
      selects = log.selects,
      changes = log.changes,
      hash = log.hash
    )
    if input.detail then output += StepOutput.Html(normaliseIds(host.innerHTML))

  // What the user does

  private def int(count: Int): Int = (random() * count).toInt
  private def choose[T](values: Vector[T]): Option[T] = Option.when(values.nonEmpty)(values(int(values.size)))

  /** Replaces the end of the text, as typing, pasting and deleting do, and tells the page. */
  private def edit(start: Int, text: String): Unit = act:
    box.setRangeText(text, start, box.value.length, "end")
    box.dispatchEvent(dom.Event("input", literal(bubbles = true)))

  private def append(text: String): Unit = edit(box.value.length, text)

  private def press(
      name: String,
      ctrl: Boolean = false,
      alt: Boolean = false,
      meta: Boolean = false,
      composing: Boolean = false
  ): Unit =
    val options = literal(
      bubbles = true,
      cancelable = true,
      key = name,
      ctrlKey = ctrl,
      altKey = alt,
      metaKey = meta,
      isComposing = composing
    )
    act(box.dispatchEvent(dom.KeyboardEvent("keydown", options)))

  private def point(event: => dom.Event): Unit =
    val items = list.queryAll("[cmdk-item]")
    if items.size > 0 then
      val item = items(int(math.min(items.size, 40)))
      act(item.dispatchEvent(event))

  /** Some of the characters of a command's name, in order: what a user remembers of it. */
  private def chooseTarget(): Vector[String] =
    val commands = app.catalog.commands
    if commands.isEmpty then Vector("?")
    else
      val name = commands(generator.pick(commands.size)).name
      val text = if generator.pick(4) == 0 then name else name.toLowerCase
      val kept = characters(text).filter(_ => generator.pick(100) < input.recall)
      if kept.isEmpty then Vector("e") else kept.take(input.length)

  private def change(update: Catalog => Catalog): Unit = act(app.setCatalog(update))
  private def randomPlace(): Int = int(app.catalog.groups.size + 1)

  private def step(op: String): Unit = op match
    case "type" =>
      if target.isEmpty then target = chooseTarget()
      val character = target.head
      target = target.tail
      append(character)
    case "typo" => append(Typos(generator.pick(Typos.length)).toString)
    case "back" =>
      val text = box.value
      edit(text.length - characters(text).lastOption.fold(0)(_.length), "")
    case "clear" =>
      target = Vector.empty
      edit(0, "")
    case "paste" =>
      val text = chooseTarget().mkString
      target = Vector.empty
      edit(0, text)
    case "down" => press("ArrowDown")
    case "up" => press("ArrowUp")
    case s"ctrl-$letter" => press(letter, ctrl = true)
    case "alt-down" => press("ArrowDown", alt = true)
    case "alt-up" => press("ArrowUp", alt = true)
    case "meta-down" => press("ArrowDown", meta = true)
    case "meta-up" => press("ArrowUp", meta = true)
    case "home" => press("Home")
    case "end" => press("End")
    case "enter" => press("Enter")
    case "compose" => press("Enter", composing = true)
    case "letter" => press("n")
    case "hover" => point(dom.PointerEvent("pointermove", literal(bubbles = true)))
    case "click" => point(dom.MouseEvent("click", literal(bubbles = true, cancelable = true)))
    case "add" =>
      val command = generator.newCommand()
      val place = randomPlace()
      change(_.withCommand(place, command))
    case "remove" => for command <- choose(app.catalog.commands) do change(_.withoutCommand(command.id))
    case "regroup" =>
      for command <- choose(app.catalog.commands) do
        val place = randomPlace()
        change(_.withoutCommand(command.id).withCommand(place, command))
    case "rename" =>
      for command <- choose(app.catalog.commands) do
        val renamed = command.copy(name = generator.newName())
        change(_.replaceCommand(renamed))
    case "disable" =>
      for command <- choose(app.catalog.commands) do
        change(_.replaceCommand(command.copy(disabled = !command.disabled)))
    case "add-group" =>
      val group = generator.newGroup(2)
      change(_.withGroup(group))
    case "drop-group" => for group <- choose(app.catalog.groups) do change(_.withoutGroup(group.id))
    case "filtering" =>
      filtering = !filtering
      val next = filtering
      act(app.setFiltering(_ => next))

object Program:
  private val HostStyle = "position: absolute; left: 0px; top: 0px; width: 640px; font: 14px/20px sans-serif"
  private val Typos = "etaoinshrdlu-_ .é"
  private val radixId = "radix-_r_([^_]*)_".r

  def run(input: Input): Vector[StepOutput] =
    val program = Program(input)
    try program.play()
    finally program.leave()

  /** React's ids count up for the lifetime of the page: number them by first appearance. */
  private def normaliseIds(html: String): String =
    val seen = mutable.HashMap.empty[String, Int]
    radixId.replaceAllIn(html, id => s"#${seen.getOrElseUpdate(id.group(1), seen.size)}")

  /** The characters, which can be two units long. */
  private def characters(text: String): Vector[String] =
    Vector.unfold(0): start =>
      Option.when(start < text.length):
        val end = text.offsetByCodePoints(start, 1)
        (text.substring(start, end), end)
