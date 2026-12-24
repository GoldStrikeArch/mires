// Entry of the Scala.js port: the seeded program of libraries/tanstack-table/reference.mjs. The
// input is read in place through an @js.native facade.
package table

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Int = js.native
  val rows: Int = js.native
  val pageSize: Int = js.native
  val repeat: Int = js.native
  val script: js.Array[String] = js.native
  val detail: Boolean = js.native

/** mulberry32: a seeded generator of [0, 1). */
final class Mulberry32(private var state: Int):
  def next(): Double =
    state += 0x6d2b79f5
    val s = state
    var t = (s ^ (s >>> 15)) * (1 | s)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val r = t ^ (t >>> 14)
    // the unsigned reading of r
    (if r < 0 then r + 4294967296.0 else r.toDouble) / 4294967296.0

  def int(n: Int): Int = math.floor(next() * n).toInt

  def pick[A](items: js.Array[A]): A = items(int(items.length))

/** The data and the script of one run. */
final class Program(input: Input):
  private val firstNames = js.Array(
    "Ada", "Alan", "Barbara", "Claude", "Dennis", "Donald", "Edsger", "Frances", "Grace", "Guido", "Hedy", "Jean",
    "John", "Karen", "Katherine", "Ken", "Leslie", "Linus", "Margaret", "Niklaus", "Radia", "Robin", "Shafi", "Tony"
  )
  private val lastNames = js.Array(
    "Allen", "Backus", "Dijkstra", "Goldwasser", "Hamilton", "Hoare", "Hopper", "Johnson", "Kernighan", "Knuth",
    "Lamarr", "Lamport", "Liskov", "Lovelace", "Milner", "Perlman", "Ritchie", "Shannon", "Thompson", "Torvalds",
    "Turing", "Wirth"
  )
  private val statuses = js.Array("relationship", "complicated", "single")
  private val regions = js.Array("north", "south", "east", "west", "central", "coast", "island")
  private val searches = js.Array("an", "er", "th", "on", "li", "gr", "zz", "a1", "7")
  private val groupings = js.Array(
    js.Array("status"),
    js.Array("region"),
    js.Array("region", "status"),
    js.Array("status", "region", "firstName")
  )
  private val columns = js.Array(
    Column(0, "firstName", SortFn.Text, FilterFn.IncludesString, AggregationFn.UniqueCount, true),
    Column(1, "lastName", SortFn.Text, FilterFn.IncludesString, AggregationFn.Count, true),
    Column(2, "code", SortFn.Alphanumeric, FilterFn.StartsWith, AggregationFn.First, true),
    Column(3, "age", SortFn.Basic, FilterFn.InNumberRange, AggregationFn.Mean, false),
    Column(4, "visits", SortFn.Basic, FilterFn.InNumberRange, AggregationFn.Sum, false),
    Column(5, "progress", SortFn.Basic, FilterFn.InNumberRange, AggregationFn.Median, false),
    Column(6, "status", SortFn.Text, FilterFn.EqualsString, AggregationFn.Count, true),
    Column(7, "region", SortFn.Text, FilterFn.EqualsString, AggregationFn.Max, true)
  )

  private val pageSize = input.pageSize
  private val detail = input.detail
  private val table =
    val people = Mulberry32(input.seed + input.salt)
    val data = js.Array[js.Array[Cell]]()
    for _ <- 0 until input.rows do data.push(makePerson(people))
    Table(data, columns, Pagination(0, pageSize))
  private val random = Mulberry32(input.seed)
  private var hash = 0
  private val out = js.Array[js.Array[Any]]()

  /** One value per column, in the order of `columns`. */
  private def makePerson(random: Mulberry32): js.Array[Cell] =
    js.Array[Cell](
      random.pick(firstNames),
      random.pick(lastNames),
      s"${"abcdefgh".charAt(random.int(8))}${random.int(400)}-${random.int(30)}",
      if random.int(40) == 0 then Cell.Undefined else (18 + random.int(60)).toDouble,
      random.int(1000).toDouble,
      random.int(10000) / 100.0,
      random.pick(statuses),
      random.pick(regions)
    )

  private def filterValue(id: String): FilterValue = id match
    case "firstName" => Search(random.pick(firstNames).substring(0, 2))
    case "lastName" => Search(random.pick(lastNames).substring(1, 3))
    case "code" => Search(s"${"ABCDEFGH".charAt(random.int(8))}${1 + random.int(9)}")
    case "age" =>
      val low = 18 + random.int(40)
      NumberRange(low, low + 5 + random.int(30))
    case "visits" =>
      val low = random.int(700)
      NumberRange(low + 300, low)
    case "progress" =>
      val low = random.int(60)
      NumberRange(low + 0.5, low + 40.25)
    case "status" => Search(random.pick(statuses))
    case _ => Search(random.pick(regions))

  private def act(op: String): Unit =
    // Every change but paging returns to the first page, as a grid does.
    if op != "page" then table.setPagination(Pagination(0, pageSize))
    op match
      case "sort" =>
        val id = random.pick(columns).id
        table.setSorting(js.Array(ColumnSort(id, random.int(2) == 1)))
      case "multisort" =>
        val first = random.int(8)
        val sort = ColumnSort(columns(first).id, random.int(2) == 1)
        val second = columns((first + 1 + random.int(7)) % 8).id
        table.setSorting(js.Array(sort, ColumnSort(second, random.int(2) == 1)))
      case "unsort" => table.setSorting(js.Array())
      case "filter" =>
        val id = random.pick(columns).id
        val value = filterValue(id)
        table.setColumnFilters(_ => js.Array(ColumnFilter(id, value)))
      case "narrow" =>
        val id = random.pick(columns).id
        val value = filterValue(id)
        table.setColumnFilters { old =>
          val next = old.filter(_.id != id)
          next.push(ColumnFilter(id, value))
          next
        }
      case "unfilter" => table.setColumnFilters(_ => js.Array())
      case "search" => table.setGlobalFilter(random.pick(searches))
      case "unsearch" => table.setGlobalFilter(null)
      case "group" => table.setGrouping(random.pick(groupings))
      case "ungroup" => table.setGrouping(js.Array())
      case "expand" => table.setExpanded(Expanded.All)
      case "open" =>
        val rows = table.getSortedRowModel().rows
        val ids = StringMap[Boolean]()
        for i <- 0 until math.min(rows.length, 5) do ids.set(rows(i).id, true)
        table.setExpanded(Expanded(ids))
      case "collapse" => table.setExpanded(Expanded(StringMap[Boolean]()))
      case "page" =>
        val pages = math.ceil(table.getPrePaginatedRowModel().rows.length.toDouble / pageSize).toInt
        table.setPagination(Pagination(random.int(math.max(pages, 1)), pageSize))

  /** `(Math.imul(hash, 31) + value) | 0` for a value that may be fractional. */
  private def mix(value: Double): Unit =
    // The remainder has the sign of the sum, so it takes one step at most to the int range. toInt
    // drops the fraction.
    val sum = (hash * 31 + value) % 4294967296.0
    hash =
      if sum >= 2147483648.0 then (sum - 4294967296.0).toInt
      else if sum <= -2147483649.0 then (sum + 4294967296.0).toInt
      else sum.toInt

  private def mix(text: String): Unit =
    for i <- 0 until text.length do hash = hash * 31 + text.charAt(i)

  /** Reads every cell of the visible page, and reports on the step. */
  private def render(op: String): Unit =
    val model = table.getRowModel()
    val cells = js.Array[js.Array[Any]]()
    for i <- 0 until model.rows.length do
      val row = model.rows(i)
      mix(row.id)
      mix(row.depth.toDouble)
      val line = js.Array[Any](row.id, row.depth, row.subRows.length)
      for j <- 0 until columns.length do
        val value = row.getValue(columns(j))
        value match
          case text: String => mix(text)
          case number: Double => mix(number)
          case _ =>
        if detail then line.push(if Cell.isUndefined(value) then null else value)
      if detail then cells.push(line)
    val step = js.Array[Any](
      op,
      table.getFilteredRowModel().flatRows.length,
      table.getGroupedRowModel().rows.length,
      table.getPrePaginatedRowModel().rows.length,
      model.rows.length,
      model.flatRows.length,
      hash
    )
    if detail then step.push(cells)
    out.push(step)

  def run(): js.Array[js.Array[Any]] =
    render("mount")
    for _ <- 0 until input.repeat do
      for i <- 0 until input.script.length do
        act(input.script(i))
        render(input.script(i))
    out

object Main:
  @JSExportTopLevel("run")
  def run(input: Input): js.Array[js.Array[Any]] = Program(input).run()
