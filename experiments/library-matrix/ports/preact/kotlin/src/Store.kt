// The table's state: js-framework-benchmark's row data, seeded, with more kinds of reorder.

private var random = Random(0)
private var nextId = 1

internal fun seed(value: Int, firstId: Int) {
    random = Random(value)
    nextId = firstId
}

private val adjectives = listOf(
    "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean", "elegant",
    "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important", "inexpensive", "cheap",
    "expensive", "fancy", "naïve",
)
private val colours = listOf(
    "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange", "紫色",
)
private val nouns = listOf(
    "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse",
    "keyboard", "🦊",
)

private fun List<String>.pick() = this[random.below(size)]
private fun label() = "${adjectives.pick()} ${colours.pick()} ${nouns.pick()}"

/** Rows are compared by identity, so an edited row is a new one. */
internal class Row(val id: Int, val label: String)

private fun createRow() = Row(nextId++, label())
private fun createRows(count: Int) = List(count) { createRow() }

private fun <T> List<T>.shuffled(): List<T> {
    val out = toMutableList()
    for (i in out.lastIndex downTo 1) {
        val j = random.below(i + 1)
        out[i] = out[j].also { out[j] = out[i] }
    }
    return out
}

internal fun <T> List<T>.sample(least: Int): List<T> {
    val shuffled = shuffled()
    return shuffled.take(least + random.below(size - least + 1))
}

internal class Table(val rows: List<Row>, val selected: Int)

internal val emptyTable = Table(emptyList(), selected = 0)

internal enum class Command {
    CREATE, APPEND, UPDATE, EDIT, SHUFFLE, SWAP, INSERT, DROP, REVERSE, CLEAR;

    val id = name.lowercase()
}

internal sealed interface Action {
    class Run(val command: Command, val count: Int) : Action
    class Select(val id: Int) : Action
    class Remove(val id: Int) : Action
}

private fun List<Row>.withTenthEdited(): List<Row> {
    val out = toMutableList()
    repeat((size + 9) / 10) {
        val index = random.below(size)
        out[index] = Row(this[index].id, label())
    }
    return out
}

private fun List<Row>.withTwoSwapped(): List<Row> {
    if (size < 2) return this
    val out = toMutableList()
    val i = random.below(size)
    val j = random.below(size)
    out[i] = this[j]
    out[j] = this[i]
    return out
}

private fun List<Row>.withInserted() = buildList {
    for (row in this@withInserted) {
        if (random.below(10) == 0) add(createRow())
        add(row)
    }
    add(createRow())
}

internal fun reduce(table: Table, action: Action): Table {
    val rows = table.rows
    return when (action) {
        is Action.Select -> Table(rows, action.id)
        is Action.Remove -> Table(rows.filter { it.id != action.id }, table.selected)
        is Action.Run -> when (action.command) {
            Command.CREATE -> Table(createRows(action.count), selected = 0)
            Command.APPEND -> Table(rows + createRows(action.count), table.selected)
            Command.UPDATE -> Table(
                rows.mapIndexed { i, row -> if (i % 10 == 0) Row(row.id, row.label + " !!!") else row },
                table.selected,
            )
            Command.EDIT -> Table(rows.withTenthEdited(), table.selected)
            Command.SHUFFLE -> Table(rows.shuffled(), table.selected)
            Command.SWAP -> Table(rows.withTwoSwapped(), table.selected)
            Command.INSERT -> Table(rows.withInserted(), table.selected)
            Command.DROP -> Table(rows.filter { random.below(10) != 0 }, table.selected)
            Command.REVERSE -> Table(rows.reversed(), table.selected)
            Command.CLEAR -> Table(emptyList(), selected = 0)
        }
    }
}
