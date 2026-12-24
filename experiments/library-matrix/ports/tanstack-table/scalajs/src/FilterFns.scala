package table

import scala.annotation.switch

sealed abstract class FilterValue
final case class Search(text: String) extends FilterValue
final case class NumberRange(min: Double, max: Double) extends FilterValue

/** The built-in filter functions with their resolvers. */
object FilterFns:
  /** Whether a filter with this value does nothing and is not kept in the state. */
  def autoRemove(value: FilterValue): Boolean = value match
    case Search(text) => text.isEmpty
    case _: NumberRange => false

  /** Normalises a filter value once, before any row is tested. */
  def resolve(filterFn: FilterFn, value: FilterValue): FilterValue = value match
    case Search(text) =>
      if filterFn == FilterFn.InNumberRange then value else Search(text.toLowerCase)
    case range: NumberRange =>
      if filterFn != FilterFn.InNumberRange then value
      else
        val min = if range.min.isNaN then Double.NegativeInfinity else range.min
        val max = if range.max.isNaN then Double.PositiveInfinity else range.max
        if min > max then NumberRange(max, min) else NumberRange(min, max)

  def test(filterFn: FilterFn, row: Row, column: Column, filterValue: FilterValue): Boolean =
    val value = row.getValue(column)
    filterValue match
      case Search(search) =>
        !Cell.isUndefined(value) && ((filterFn: @switch) match
          case FilterFn.IncludesString => Cell.toText(value).toLowerCase.contains(search)
          case FilterFn.StartsWith => Cell.toText(value).toLowerCase.startsWith(search)
          case FilterFn.EqualsString => Cell.toText(value).toLowerCase == search
          case FilterFn.InNumberRange => false
        )
      case range: NumberRange =>
        value match
          case number: Double if filterFn == FilterFn.InNumberRange =>
            number >= range.min && number <= range.max
          case _ => false
