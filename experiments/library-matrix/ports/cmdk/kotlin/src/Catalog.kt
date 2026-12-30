/** The commands of the palette and their generator. */
enum class CommandKind { TextChild, ExplicitValue, ElementChild }

enum class HeadingStyle { Missing, Element, Title }

data class Command(
    val id: String,
    val name: String,
    val kind: CommandKind,
    val keywords: List<String>,
    val shortcut: String,
    val disabled: Boolean,
)

data class CommandGroup(
    val id: String,
    val title: String,
    val style: HeadingStyle,
    val pinned: Boolean,
    val commands: List<Command>,
)

class Catalog(val loose: List<Command>, val groups: List<CommandGroup>) {
    val commands get() = loose + groups.flatMap { it.commands }

    /** Changes the list that has the command. The other groups stay the same objects. */
    private fun change(id: String, change: (List<Command>) -> List<Command>): Catalog {
        fun has(commands: List<Command>) = commands.any { it.id == id }
        return Catalog(
            if (has(loose)) change(loose) else loose,
            groups.map { if (has(it.commands)) it.copy(commands = change(it.commands)) else it },
        )
    }

    fun withoutCommand(id: String) = change(id) { commands -> commands.filter { it.id != id } }

    fun replaceCommand(next: Command) =
        change(next.id) { commands -> commands.map { if (it.id == next.id) next else it } }

    /** [place] 0 is the list outside the groups, [place] n the n-th group. */
    fun withCommand(place: Int, command: Command) =
        if (place == 0) {
            Catalog(loose + command, groups)
        } else {
            Catalog(
                loose,
                groups.mapIndexed { n, group ->
                    if (n == place - 1) group.copy(commands = group.commands + command) else group
                },
            )
        }

    fun withGroup(group: CommandGroup) = Catalog(loose, groups + group)

    fun withoutGroup(id: String) = Catalog(loose, groups.filter { it.id != id })
}

class CatalogGenerator(
    private val random: () -> Double,
    private val distinct: Int,
    private val disabledShare: Int,
    private val blank: Boolean,
    private val pinned: Boolean,
) {
    private var nextCommand = 0
    private var nextGroup = 0

    fun pick(count: Int) = (random() * count).toInt()

    private fun <T> choose(values: List<T>) = values[pick(values.size)]

    private fun nameFor(n: Int) = "${choose(verbs)} ${choose(nouns)} ${n % distinct}"

    fun newName() = nameFor(nextCommand++)

    /** The arguments take their random numbers in the order in which they are written. */
    fun newCommand(): Command {
        val n = nextCommand++
        return Command(
            id = "c$n",
            kind = choose(CommandKind.entries),
            name = if (blank && n == 0) "" else nameFor(n),
            keywords = List(pick(4)) { choose(keywordTexts) },
            shortcut = "Ctrl+${'A' + pick(26)}",
            disabled = pick(100) < disabledShare,
        )
    }

    fun newGroup(size: Int): CommandGroup {
        val n = nextGroup++
        return CommandGroup(
            id = "g$n",
            title = "${choose(headings)} $n",
            style = when (n % 4) {
                3 -> HeadingStyle.Missing
                1 -> HeadingStyle.Element
                else -> HeadingStyle.Title
            },
            pinned = pinned && n == 0,
            commands = List(size) { newCommand() },
        )
    }

    fun newCatalog(commands: Int, groups: Int): Catalog {
        val share = commands / (groups + 1)
        val loose = List(commands - share * groups) { newCommand() }
        return Catalog(loose, List(groups) { newGroup(share) })
    }
}

private val verbs = listOf(
    "Open", "Close", "Toggle", "New", "Copy", "Find in", "Go to", "Öffnen", "切り替え", "Créer", "Re-run", "Показать",
)

private val nouns = listOf(
    "File", "Folder", "Terminal", "Settings", "Color Theme", "Größe", "設定", "Emoji 😀 Picker", "Git: Commit",
    "user_name", "C++ Snippet", "İstanbul Office", "src/lib.rs", "Keyboard (All)", "Café \"Menu\"", "Split & Join",
)

private val keywordTexts = listOf(
    "edit", "view", "window", "version control", "New File", "größe", "設定", "search_all", "two-way", " padded ",
)

private val headings = listOf("Files", "Ansicht", "ヘルプ", "Git & More", "Settings")
