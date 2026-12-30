package cmdk

/** The commands of the palette and their generator. */
enum CommandKind:
  case TextChild, ExplicitValue, ElementChild

enum HeadingStyle:
  case Missing, Element, Title

final case class Command(
    id: String,
    name: String,
    kind: CommandKind,
    keywords: Vector[String],
    shortcut: String,
    disabled: Boolean
)

final case class CommandGroup(
    id: String,
    title: String,
    style: HeadingStyle,
    pinned: Boolean,
    commands: Vector[Command]
)

final case class Catalog(loose: Vector[Command], groups: Vector[CommandGroup]):
  def commands: Vector[Command] = loose ++ groups.flatMap(_.commands)

  /** Changes the list that has the command. The other groups stay the same objects. */
  private def change(id: String)(change: Vector[Command] => Vector[Command]): Catalog =
    def has(commands: Vector[Command]) = commands.exists(_.id == id)
    Catalog(
      if has(loose) then change(loose) else loose,
      groups.map(group => if has(group.commands) then group.copy(commands = change(group.commands)) else group)
    )

  def withoutCommand(id: String): Catalog = change(id)(_.filterNot(_.id == id))

  def replaceCommand(next: Command): Catalog =
    change(next.id)(_.map(command => if command.id == next.id then next else command))

  /** `place` 0 is the list outside the groups, `place` n the n-th group. */
  def withCommand(place: Int, command: Command): Catalog =
    if place == 0 then copy(loose = loose :+ command)
    else
      val group = groups(place - 1)
      copy(groups = groups.updated(place - 1, group.copy(commands = group.commands :+ command)))

  def withGroup(group: CommandGroup): Catalog = copy(groups = groups :+ group)
  def withoutGroup(id: String): Catalog = copy(groups = groups.filterNot(_.id == id))

final class CatalogGenerator(
    random: () => Double,
    distinct: Int,
    disabledShare: Int,
    blank: Boolean,
    pinned: Boolean
):
  import CatalogGenerator.*

  private val commandNumbers = Iterator.from(0)
  private val groupNumbers = Iterator.from(0)

  def pick(count: Int): Int = (random() * count).toInt
  private def choose[T](values: IndexedSeq[T]): T = values(pick(values.size))
  private def nameFor(n: Int) = s"${choose(verbs)} ${choose(nouns)} ${n % distinct}"
  def newName(): String = nameFor(commandNumbers.next())

  /** The arguments take their random numbers in the order in which they are written. */
  def newCommand(): Command =
    val n = commandNumbers.next()
    val kind = choose(kinds)
    val name = if blank && n == 0 then "" else nameFor(n)
    Command(
      id = s"c$n",
      name = name,
      kind = kind,
      keywords = Vector.fill(pick(4))(choose(keywords)),
      shortcut = s"Ctrl+${('A' + pick(26)).toChar}",
      disabled = pick(100) < disabledShare
    )

  def newGroup(size: Int): CommandGroup =
    val n = groupNumbers.next()
    CommandGroup(
      id = s"g$n",
      title = s"${choose(headings)} $n",
      style = n % 4 match
        case 3 => HeadingStyle.Missing
        case 1 => HeadingStyle.Element
        case _ => HeadingStyle.Title
      ,
      pinned = pinned && n == 0,
      commands = Vector.fill(size)(newCommand())
    )

  def newCatalog(commands: Int, groups: Int): Catalog =
    val share = commands / (groups + 1)
    val loose = Vector.fill(commands - share * groups)(newCommand())
    Catalog(loose, Vector.fill(groups)(newGroup(share)))

object CatalogGenerator:
  private val kinds = CommandKind.values.toVector

  private val verbs = Vector(
    "Open", "Close", "Toggle", "New", "Copy", "Find in", "Go to", "Öffnen", "切り替え", "Créer", "Re-run", "Показать"
  )

  private val nouns = Vector(
    "File", "Folder", "Terminal", "Settings", "Color Theme", "Größe", "設定", "Emoji 😀 Picker", "Git: Commit",
    "user_name", "C++ Snippet", "İstanbul Office", "src/lib.rs", "Keyboard (All)", "Café \"Menu\"", "Split & Join"
  )

  private val keywords =
    Vector("edit", "view", "window", "version control", "New File", "größe", "設定", "search_all", "two-way", " padded ")

  private val headings = Vector("Files", "Ansicht", "ヘルプ", "Git & More", "Settings")
