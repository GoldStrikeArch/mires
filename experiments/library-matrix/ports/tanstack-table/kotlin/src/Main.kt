// Entry of the Kotlin/JS port: the seeded program of libraries/tanstack-table/reference.mjs. The
// input is read in place through an external interface. `run` is a native ES module export through
// @JsExport.

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.truncate
import table.AggregationFn
import table.Cell
import table.Column
import table.ColumnFilter
import table.ColumnSort
import table.Expanded
import table.FilterFn
import table.FilterValue
import table.Pagination
import table.SortFn
import table.Table

external interface Input {
    val seed: Int
    val salt: Int
    val rows: Int
    val pageSize: Int
    val repeat: Int
    val script: Array<String>
    val detail: Boolean
}

/** mulberry32: a seeded generator of [0, 1). */
private class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        val s = state
        var t = (s xor (s ushr 15)) * (1 or s)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val r = t xor (t ushr 14)
        // the unsigned reading of r
        return (if (r < 0) r + 4294967296.0 else r.toDouble()) / 4294967296.0
    }

    fun int(n: Int): Int = floor(next() * n).toInt()

    fun <T> pick(items: List<T>): T = items[int(items.size)]
}

/** `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. */
private fun mix(hash: Int, value: Double): Int {
    // The remainder has the sign of the sum, so it takes one step at most to the int range.
    val sum = truncate(hash * 31 + value) % 4294967296.0
    return when {
        sum >= 2147483648.0 -> (sum - 4294967296.0).toInt()
        sum < -2147483648.0 -> (sum + 4294967296.0).toInt()
        else -> sum.toInt()
    }
}

private fun mix(hash: Int, text: String): Int {
    var result = hash
    for (i in 0 until text.length) result = result * 31 + text[i].code
    return result
}

/** The data and the script of one run. */
private class Program(private val input: Input) {
    private val firstNames = listOf(
        "Ada", "Alan", "Barbara", "Claude", "Dennis", "Donald", "Edsger", "Frances", "Grace", "Guido", "Hedy",
        "Jean", "John", "Karen", "Katherine", "Ken", "Leslie", "Linus", "Margaret", "Niklaus", "Radia", "Robin",
        "Shafi", "Tony",
    )
    private val lastNames = listOf(
        "Allen", "Backus", "Dijkstra", "Goldwasser", "Hamilton", "Hoare", "Hopper", "Johnson", "Kernighan",
        "Knuth", "Lamarr", "Lamport", "Liskov", "Lovelace", "Milner", "Perlman", "Ritchie", "Shannon",
        "Thompson", "Torvalds", "Turing", "Wirth",
    )
    private val statuses = listOf("relationship", "complicated", "single")
    private val regions = listOf("north", "south", "east", "west", "central", "coast", "island")
    private val searches = listOf("an", "er", "th", "on", "li", "gr", "zz", "a1", "7")
    private val groupings = listOf(
        listOf("status"),
        listOf("region"),
        listOf("region", "status"),
        listOf("status", "region", "firstName"),
    )
    private val columns = arrayListOf(
        Column(0, "firstName", SortFn.Text, FilterFn.IncludesString, AggregationFn.UniqueCount, true),
        Column(1, "lastName", SortFn.Text, FilterFn.IncludesString, AggregationFn.Count, true),
        Column(2, "code", SortFn.Alphanumeric, FilterFn.StartsWith, AggregationFn.First, true),
        Column(3, "age", SortFn.Basic, FilterFn.InNumberRange, AggregationFn.Mean, false),
        Column(4, "visits", SortFn.Basic, FilterFn.InNumberRange, AggregationFn.Sum, false),
        Column(5, "progress", SortFn.Basic, FilterFn.InNumberRange, AggregationFn.Median, false),
        Column(6, "status", SortFn.Text, FilterFn.EqualsString, AggregationFn.Count, true),
        Column(7, "region", SortFn.Text, FilterFn.EqualsString, AggregationFn.Max, true),
    )

    private val pageSize = input.pageSize
    private val table: Table
    private val random = Mulberry32(input.seed)
    private var hash = 0
    private val out = ArrayList<Array<Any?>>()

    init {
        val people = Mulberry32(input.seed + input.salt)
        val data = ArrayList<Array<Cell>>()
        for (i in 0 until input.rows) data.add(makePerson(people))
        table = Table(data, columns, Pagination(0, pageSize))
    }

    /** One value per column, in the order of [columns]. */
    private fun makePerson(random: Mulberry32): Array<Cell> = arrayOf(
        random.pick(firstNames),
        random.pick(lastNames),
        "${"abcdefgh"[random.int(8)]}${random.int(400)}-${random.int(30)}",
        if (random.int(40) == 0) null else (18 + random.int(60)).toDouble(),
        random.int(1000).toDouble(),
        random.int(10000) / 100.0,
        random.pick(statuses),
        random.pick(regions),
    )

    private fun filterValue(id: String): FilterValue = when (id) {
        "firstName" -> FilterValue.Search(random.pick(firstNames).substring(0, 2))
        "lastName" -> FilterValue.Search(random.pick(lastNames).substring(1, 3))
        "code" -> FilterValue.Search("${"ABCDEFGH"[random.int(8)]}${1 + random.int(9)}")
        "age" -> {
            val low = 18.0 + random.int(40)
            FilterValue.Range(low, low + 5 + random.int(30))
        }
        "visits" -> {
            val low = random.int(700).toDouble()
            FilterValue.Range(low + 300, low)
        }
        "progress" -> {
            val low = random.int(60)
            FilterValue.Range(low + 0.5, low + 40.25)
        }
        "status" -> FilterValue.Search(random.pick(statuses))
        else -> FilterValue.Search(random.pick(regions))
    }

    private fun act(op: String) {
        // Every change but paging returns to the first page, as a grid does.
        if (op != "page") table.setPagination(Pagination(0, pageSize))
        when (op) {
            "sort" -> {
                val column = random.pick(columns)
                table.setSorting(arrayListOf(ColumnSort(column.id, random.int(2) == 1)))
            }
            "multisort" -> {
                val first = random.int(8)
                val sort = ColumnSort(columns[first].id, random.int(2) == 1)
                val second = columns[(first + 1 + random.int(7)) % 8]
                table.setSorting(arrayListOf(sort, ColumnSort(second.id, random.int(2) == 1)))
            }
            "unsort" -> table.setSorting(ArrayList())
            "filter" -> {
                val id = random.pick(columns).id
                val value = filterValue(id)
                table.setColumnFilters { arrayListOf(ColumnFilter(id, value)) }
            }
            "narrow" -> {
                val id = random.pick(columns).id
                val value = filterValue(id)
                table.setColumnFilters { old ->
                    old.filterTo(ArrayList()) { it.id != id }.apply { add(ColumnFilter(id, value)) }
                }
            }
            "unfilter" -> table.setColumnFilters { ArrayList() }
            "search" -> table.setGlobalFilter(random.pick(searches))
            "unsearch" -> table.setGlobalFilter(null)
            "group" -> table.setGrouping(random.pick(groupings))
            "ungroup" -> table.setGrouping(emptyList())
            "expand" -> table.setExpanded(Expanded.All)
            "open" -> table.setExpanded(
                Expanded.Rows(table.getSortedRowModel().rows.take(5).associateTo(HashMap()) { it.id to true }),
            )
            "collapse" -> table.setExpanded(Expanded.Rows(HashMap()))
            "page" -> {
                val pages = ceil(table.getPrePaginatedRowModel().rows.size.toDouble() / pageSize).toInt()
                table.setPagination(Pagination(random.int(max(pages, 1)), pageSize))
            }
        }
    }

    /** Reads every cell of the visible page, and reports on the step. */
    private fun render(op: String) {
        val model = table.getRowModel()
        val cells = ArrayList<Array<Any?>>()
        for (row in model.rows) {
            hash = mix(mix(hash, row.id), row.depth.toDouble())
            val line = arrayListOf<Any?>(row.id, row.depth, row.subRows.size)
            for (column in columns) {
                val value = row.getValue(column)
                if (value is String) hash = mix(hash, value) else if (value is Double) hash = mix(hash, value)
                if (input.detail) line.add(value)
            }
            if (input.detail) cells.add(line.toTypedArray())
        }
        val step = arrayListOf<Any?>(
            op,
            table.getFilteredRowModel().flatRows.size,
            table.getGroupedRowModel().rows.size,
            table.getPrePaginatedRowModel().rows.size,
            model.rows.size,
            model.flatRows.size,
            hash,
        )
        if (input.detail) step.add(cells.toTypedArray())
        out.add(step.toTypedArray())
    }

    fun run(): Array<Array<Any?>> {
        render("mount")
        repeat(input.repeat) {
            for (op in input.script) {
                act(op)
                render(op)
            }
        }
        return out.toTypedArray()
    }
}

@JsExport
fun run(input: Input): Array<Array<Any?>> = Program(input).run()
