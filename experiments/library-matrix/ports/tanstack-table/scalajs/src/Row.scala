// Columns, rows and `row.getValue`, with the aggregation functions that a group row's values need.
package table

import scala.annotation.switch
import scala.scalajs.js

type SortFn = Int
object SortFn:
  final val Text = 0
  final val Alphanumeric = 1
  final val Basic = 2

type FilterFn = Int
object FilterFn:
  final val IncludesString = 0
  final val StartsWith = 1
  final val EqualsString = 2
  final val InNumberRange = 3

type AggregationFn = Int
object AggregationFn:
  final val Sum = 0
  final val Mean = 1
  final val Median = 2
  final val Max = 3
  final val Count = 4
  final val UniqueCount = 5
  final val First = 6

/** A column definition. `index` is its slot in the data rows and in the caches; `sortUndefined` is
  * the order of an undefined value against a defined one, 0 to leave it to `sortFn`.
  */
final class Column(
    val index: Int,
    val id: String,
    val sortFn: SortFn,
    val filterFn: FilterFn,
    val aggregationFn: AggregationFn,
    val enableGlobalFilter: Boolean,
    val sortUndefined: Int = 1,
    val invertSorting: Boolean = false
)

/** A filter mark: whether a row passes a filter, or that the filter was not tried. */
type Mark = Int
object Mark:
  final val Untested = 0
  final val Passed = 1
  final val Failed = 2

  def slots(columnCount: Int): js.Array[Mark] =
    val slots = js.Array[Mark]()
    for _ <- 0 to columnCount do slots.push(Untested)
    slots

final class Row(
    val id: String,
    val index: Int,
    val original: js.Array[Cell],
    var depth: Int,
    var parentId: String | Null,
    var subRows: js.Array[Row],
    val valuesCache: js.Array[Cell],
    val uniqueValuesCache: js.Array[js.Array[Cell] | Null],
    val groupingValuesCache: js.Array[Cell],
    /** One mark per column, and the global filter's in the last slot. */
    var columnFilters: js.Array[Mark],
    var columnFiltersMeta: js.Array[Cell],
    var group: Group | Null
):
  /** A copy with other sub-rows, which shares everything else. */
  def withSubRows(subRows: js.Array[Row]): Row =
    Row(
      id,
      index,
      original,
      depth,
      parentId,
      subRows,
      valuesCache,
      uniqueValuesCache,
      groupingValuesCache,
      columnFilters,
      columnFiltersMeta,
      group
    )

  def getValue(column: Column): Cell =
    val group = this.group
    if group != null then group.asInstanceOf[Group].getValue(column)
    else
      val value = valuesCache(column.index)
      if !Cell.isUnset(value) then value
      else
        val computed = original(column.index)
        valuesCache(column.index) = computed
        computed

object Row:
  def create(
      columnCount: Int,
      id: String,
      original: js.Array[Cell],
      index: Int,
      depth: Int,
      parentId: String | Null
  ): Row =
    val uniqueValuesCache = js.Array[js.Array[Cell] | Null]()
    for _ <- 0 until columnCount do uniqueValuesCache.push(null)
    Row(
      id,
      index,
      original,
      depth,
      parentId,
      subRows = js.Array(),
      valuesCache = Cell.slots(columnCount),
      uniqueValuesCache = uniqueValuesCache,
      groupingValuesCache = Cell.slots(columnCount),
      columnFilters = Mark.slots(columnCount),
      columnFiltersMeta = Cell.slots(columnCount),
      group = null
    )

/** What makes a row a group. A sorted clone of the row shares it. `rows` are the rows of the group
  * before the next level of grouping, and `subRows` the sub-rows as grouped, not as sorted.
  */
final class Group(
    val groupingColumn: Column,
    val groupingValue: String,
    val leafRows: js.Array[Row],
    grouping: js.Array[Column],
    depth: Int,
    rows: js.Array[Row],
    subRows: js.Array[Row],
    valuesCache: js.Array[Cell]
):
  private var aggregationValuesCache: js.Array[Cell] | Null = null

  def getValue(column: Column): Cell =
    val index = column.index
    val position = groupingIndex(column)
    if position != -1 && position <= depth then
      val value = valuesCache(index)
      if !Cell.isUnset(value) then value
      else
        val computed = rows(0).getValue(column)
        valuesCache(index) = computed
        computed
    else
      if aggregationValuesCache == null then aggregationValuesCache = Cell.slots(valuesCache.length)
      val cache = aggregationValuesCache.asInstanceOf[js.Array[Cell]]
      val value = cache(index)
      if !Cell.isUnset(value) then value
      else
        val computed = aggregate(column)
        cache(index) = computed
        computed

  private def groupingIndex(column: Column): Int =
    var i = 0
    while i < grouping.length && grouping(i).index != column.index do i += 1
    if i < grouping.length then i else -1

  private def aggregate(column: Column): Cell =
    (column.aggregationFn: @switch) match
      case AggregationFn.Sum =>
        if canMerge(column) then Aggregation.sum(subRowResults(column)) else sum(column)
      case AggregationFn.Mean => mean(column)
      case AggregationFn.Median => medianOfRows(column)
      case AggregationFn.Max =>
        if canMerge(column) then Aggregation.max(subRowResults(column)) else max(column)
      case AggregationFn.Count =>
        if canMerge(column) then Aggregation.sum(subRowResults(column)) else rows.length.toDouble
      case AggregationFn.UniqueCount => uniqueCount(column)
      case AggregationFn.First =>
        if canMerge(column) then subRowResults(column)(0)
        else if rows.length > 0 then rows(0).getValue(column)
        else Cell.Undefined

  /** Whether the sub-rows are groups by another column, whose own results can be merged. */
  private def canMerge(column: Column): Boolean =
    var i = 0
    while i < subRows.length && {
        val group = subRows(i).group
        group != null && group.asInstanceOf[Group].groupingColumn.index != column.index
      }
    do i += 1
    i > 0 && i == subRows.length

  private def subRowResults(column: Column): js.Array[Cell] =
    val results = js.Array[Cell]()
    for i <- 0 until subRows.length do results.push(subRows(i).getValue(column))
    results

  private def sum(column: Column): Double =
    var sum = 0.0
    for i <- 0 until rows.length do
      rows(i).getValue(column) match
        case number: Double => sum += number
        case _ =>
    sum

  private def mean(column: Column): Cell =
    var count = 0
    var sum = 0.0
    for i <- 0 until rows.length do
      val value = rows(i).getValue(column)
      if !Cell.isUndefined(value) then
        val number = Cell.toNumber(value)
        if !number.isNaN then
          count += 1
          sum += number
    if count > 0 then sum / count else Cell.Undefined

  private def medianOfRows(column: Column): Cell =
    val values = js.Array[Double]()
    for i <- 0 until rows.length do
      rows(i).getValue(column) match
        case number: Double => values.push(number)
        case _ =>
    if values.length > 0 then Aggregation.median(values) else Cell.Undefined

  private def max(column: Column): Cell =
    var max: Cell = Cell.Undefined
    for i <- 0 until rows.length do max = Aggregation.larger(max, rows(i).getValue(column))
    max

  private def uniqueCount(column: Column): Double =
    val values = ValueSet()
    for i <- 0 until rows.length do values.add(rows(i).getValue(column))
    values.size.toDouble

object Aggregation:
  /** The larger of a running maximum and a value; only numbers count. */
  def larger(max: Cell, value: Cell): Cell = value match
    case number: Double =>
      max match
        case current: Double if number <= current => max
        case _ => value
    case _ => max

  def max(results: js.Array[Cell]): Cell =
    var max: Cell = Cell.Undefined
    for i <- 0 until results.length do max = larger(max, results(i))
    max

  def sum(results: js.Array[Cell]): Double =
    var sum = 0.0
    for i <- 0 until results.length do
      results(i) match
        case number: Double => sum += number
        case _ =>
    sum

  /** The bounded quickselect. */
  def median(values: js.Array[Double]): Double =
    val length = values.length
    val mid = length / 2
    val isOdd = (length & 1) == 1
    var left = 0
    var right = length - 1
    var budget = if hasNaN(values) then 0 else length * 8
    var sorted = false
    var searching = true
    while searching && left < right do
      budget -= right - left + 1
      if budget < 0 then
        values.sort((a, b) => if a < b then -1 else if a > b then 1 else 0)
        sorted = true
        searching = false
      else
        val pivot = values((left + right) / 2)
        var i = left
        var j = right
        while i <= j do
          while values(i) < pivot do i += 1
          while values(j) > pivot do j -= 1
          if i <= j then
            val temp = values(i)
            values(i) = values(j)
            values(j) = temp
            i += 1
            j -= 1
        if mid <= j then right = j
        else if mid >= i then left = i
        else searching = false
    if isOdd then values(mid)
    else if sorted then (values(mid - 1) + values(mid)) / 2
    else
      var lower = values(0)
      for i <- 1 until mid do
        val value = values(i)
        if value > lower then lower = value
      (lower + values(mid)) / 2

  private def hasNaN(values: js.Array[Double]): Boolean =
    var i = 0
    while i < values.length && !values(i).isNaN do i += 1
    i < values.length
