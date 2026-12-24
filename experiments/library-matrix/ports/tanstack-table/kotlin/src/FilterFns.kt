// The built-in filter functions with their resolvers.

package table

sealed interface FilterValue {
    data class Search(val text: String) : FilterValue
    data class Range(val min: Double, val max: Double) : FilterValue
}

/** Whether a filter with this value does nothing and is not kept in the state. */
internal fun autoRemove(value: FilterValue): Boolean = value is FilterValue.Search && value.text.isEmpty()

/** Normalises a filter value once, before any row is tested. */
internal fun resolveFilterValue(filterFn: FilterFn, value: FilterValue): FilterValue = when (value) {
    is FilterValue.Search ->
        if (filterFn == FilterFn.InNumberRange) value else FilterValue.Search(value.text.lowercase())
    is FilterValue.Range -> if (filterFn != FilterFn.InNumberRange) value else {
        val min = if (value.min.isNaN()) Double.NEGATIVE_INFINITY else value.min
        val max = if (value.max.isNaN()) Double.POSITIVE_INFINITY else value.max
        if (min > max) FilterValue.Range(max, min) else FilterValue.Range(min, max)
    }
}

/** The text to compare with a search, null for an undefined value. */
private fun searchedText(value: Cell): String? = if (value == null) null else cellToString(value).lowercase()

private fun inNumberRange(value: Cell, range: FilterValue.Range): Boolean =
    value is Double && !value.isNaN() && value >= range.min && value <= range.max

internal fun testFilter(filterFn: FilterFn, row: Row, column: Column, filterValue: FilterValue): Boolean {
    val value = row.getValue(column)
    return when (filterValue) {
        is FilterValue.Search -> when (filterFn) {
            FilterFn.IncludesString -> searchedText(value)?.contains(filterValue.text) ?: false
            FilterFn.StartsWith -> searchedText(value)?.startsWith(filterValue.text) ?: false
            FilterFn.EqualsString -> searchedText(value) == filterValue.text
            FilterFn.InNumberRange -> false
        }
        is FilterValue.Range -> when (filterFn) {
            FilterFn.InNumberRange -> inNumberRange(value, filterValue)
            else -> false
        }
    }
}
