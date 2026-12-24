// Columns, rows and `row.getValue`, with the aggregation functions that a group row's values need.

package table

enum class SortFn { Text, Alphanumeric, Basic }

enum class FilterFn { IncludesString, StartsWith, EqualsString, InNumberRange }

enum class AggregationFn { Sum, Mean, Median, Max, Count, UniqueCount, First }

/**
 * A column definition. [index] is its slot in the data rows and in the caches. [sortUndefined] is
 * the order of an undefined value against a defined one, 0 to leave it to [sortFn].
 */
class Column(
    val index: Int,
    val id: String,
    val sortFn: SortFn,
    val filterFn: FilterFn,
    val aggregationFn: AggregationFn,
    val enableGlobalFilter: Boolean,
    val sortUndefined: Int = 1,
    val invertSorting: Boolean = false,
)

class Row(
    val id: String,
    val index: Int,
    val original: Array<Cell>,
    var depth: Int,
    var parentId: String?,
    var subRows: ArrayList<Row>,
    internal val valuesCache: Array<Cell>,
    private val uniqueValuesCache: Array<ArrayList<Cell>?>,
    private val groupingValuesCache: Array<Cell>,
    /** Whether the row passes each column's filter, and the global filter in the last slot. */
    internal var columnFilters: Array<Boolean?>,
    internal var columnFiltersMeta: Array<Cell>,
    internal var group: Group?,
) {
    /** A copy with other sub-rows, which shares everything else. */
    internal fun withSubRows(subRows: ArrayList<Row>) = Row(
        id, index, original, depth, parentId, subRows, valuesCache, uniqueValuesCache, groupingValuesCache,
        columnFilters, columnFiltersMeta, group,
    )

    fun getValue(column: Column): Cell {
        val group = group
        if (group != null) return group.getValue(column)
        val value = valuesCache[column.index]
        if (value !== Unset) return value
        val computed = original[column.index]
        valuesCache[column.index] = computed
        return computed
    }
}

internal fun createRow(
    columnCount: Int, id: String, original: Array<Cell>, index: Int, depth: Int, parentId: String?,
) = Row(
    id, index, original, depth, parentId,
    subRows = ArrayList(),
    valuesCache = slots(columnCount),
    uniqueValuesCache = arrayOfNulls(columnCount),
    groupingValuesCache = slots(columnCount),
    columnFilters = filterSlots(columnCount),
    columnFiltersMeta = slots(columnCount),
    group = null,
)

internal fun filterSlots(columnCount: Int): Array<Boolean?> = arrayOfNulls(columnCount + 1)

/**
 * What makes a row a group. A sorted clone of the row shares it. [rows] are the rows of the group
 * before the next level of grouping, and [subRows] the sub-rows as grouped, not as sorted.
 */
class Group(
    private val groupingColumn: Column,
    val groupingValue: String,
    val leafRows: ArrayList<Row>,
    private val grouping: ArrayList<Column>,
    private val depth: Int,
    private val rows: ArrayList<Row>,
    private val subRows: ArrayList<Row>,
    private val valuesCache: Array<Cell>,
) {
    private var aggregationValuesCache: Array<Cell>? = null

    fun getValue(column: Column): Cell {
        val index = column.index
        val groupingIndex = groupingIndex(column)
        if (groupingIndex != -1 && groupingIndex <= depth) {
            val value = valuesCache[index]
            if (value !== Unset) return value
            val computed = rows[0].getValue(column)
            valuesCache[index] = computed
            return computed
        }
        val cache = aggregationValuesCache ?: slots(valuesCache.size).also { aggregationValuesCache = it }
        val value = cache[index]
        if (value !== Unset) return value
        val computed = aggregate(column)
        cache[index] = computed
        return computed
    }

    private fun groupingIndex(column: Column): Int {
        for (i in 0 until grouping.size) {
            if (grouping[i].index == column.index) return i
        }
        return -1
    }

    private fun aggregate(column: Column): Cell = when (column.aggregationFn) {
        AggregationFn.Sum -> if (canMerge(column)) sumResults(subRowResults(column)) else sum(column)
        AggregationFn.Mean -> mean(column)
        AggregationFn.Median -> medianOfRows(column)
        AggregationFn.Max -> if (canMerge(column)) maxResult(subRowResults(column)) else max(column)
        AggregationFn.Count -> if (canMerge(column)) sumResults(subRowResults(column)) else rows.size.toDouble()
        AggregationFn.UniqueCount -> uniqueCount(column)
        AggregationFn.First -> when {
            canMerge(column) -> subRowResults(column)[0]
            rows.isEmpty() -> null
            else -> rows[0].getValue(column)
        }
    }

    /** Whether the sub-rows are groups by another column, whose own results can be merged. */
    private fun canMerge(column: Column): Boolean {
        for (i in 0 until subRows.size) {
            val group = subRows[i].group
            if (group == null || group.groupingColumn.index == column.index) return false
        }
        return subRows.size > 0
    }

    private fun subRowResults(column: Column): ArrayList<Cell> {
        val results = ArrayList<Cell>()
        for (i in 0 until subRows.size) results.add(subRows[i].getValue(column))
        return results
    }

    private fun sum(column: Column): Double {
        var sum = 0.0
        for (i in 0 until rows.size) {
            val value = rows[i].getValue(column)
            if (value is Double) sum += value
        }
        return sum
    }

    private fun mean(column: Column): Double? {
        var count = 0
        var sum = 0.0
        for (i in 0 until rows.size) {
            val value = rows[i].getValue(column) ?: continue
            val number = cellToNumber(value)
            if (!number.isNaN()) {
                count++
                sum += number
            }
        }
        return if (count > 0) sum / count else null
    }

    private fun medianOfRows(column: Column): Double? {
        val values = ArrayList<Double>()
        for (i in 0 until rows.size) {
            val value = rows[i].getValue(column)
            if (value is Double) values.add(value)
        }
        return if (values.size > 0) median(values) else null
    }

    private fun max(column: Column): Cell {
        var max: Cell = null
        for (i in 0 until rows.size) max = larger(max, rows[i].getValue(column))
        return max
    }

    private fun uniqueCount(column: Column): Double {
        val values = HashSet<Cell>()
        for (i in 0 until rows.size) values.add(rows[i].getValue(column))
        return values.size.toDouble()
    }
}

/** The larger of a running maximum and a value; only numbers count. */
private fun larger(max: Cell, value: Cell): Cell =
    if (value is Double && !(max is Double && value <= max)) value else max

private fun maxResult(results: ArrayList<Cell>): Cell {
    var max: Cell = null
    for (i in 0 until results.size) max = larger(max, results[i])
    return max
}

private fun sumResults(results: ArrayList<Cell>): Double {
    var sum = 0.0
    for (i in 0 until results.size) {
        val value = results[i]
        if (value is Double) sum += value
    }
    return sum
}

/** The bounded quickselect. */
private fun median(values: ArrayList<Double>): Double {
    val length = values.size
    val mid = length / 2
    val isOdd = length and 1 == 1
    var left = 0
    var right = length - 1
    var budget = if (values.any { it.isNaN() }) 0 else length * 8
    while (left < right) {
        budget -= right - left + 1
        if (budget < 0) {
            values.sort()
            return if (isOdd) values[mid] else (values[mid - 1] + values[mid]) / 2
        }
        val pivot = values[(left + right) / 2]
        var i = left
        var j = right
        while (i <= j) {
            while (values[i] < pivot) i++
            while (values[j] > pivot) j--
            if (i <= j) {
                val temp = values[i]
                values[i++] = values[j]
                values[j--] = temp
            }
        }
        if (mid <= j) right = j else if (mid >= i) left = i else break
    }
    if (isOdd) return values[mid]
    var lower = values[0]
    for (i in 1 until mid) {
        if (values[i] > lower) lower = values[i]
    }
    return (lower + values[mid]) / 2
}
