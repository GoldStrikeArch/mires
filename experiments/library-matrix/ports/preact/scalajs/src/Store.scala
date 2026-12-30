package preact

/** Rows are compared by identity, so an edited row is a new one. */
final class Row(val id: Int, val label: String)

final class Table(val rows: Vector[Row], val selected: Int)

enum Command:
  case Create, Append, Update, Edit, Shuffle, Swap, Insert, Drop, Reverse, Clear

  def id: String = toString.toLowerCase

enum Action:
  case Run(command: Command, count: Int)
  case Select(id: Int)
  case Remove(id: Int)

/** The table's state: js-framework-benchmark's row data, seeded, with more kinds of reorder. */
object Store:
  private var random = Random(0)
  private var nextId = 1

  val emptyTable: Table = Table(Vector.empty, selected = 0)

  def seed(value: Int, firstId: Int): Unit =
    random = Random(value)
    nextId = firstId

  private val adjectives = Vector(
    "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean", "elegant",
    "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important", "inexpensive", "cheap",
    "expensive", "fancy", "naïve")
  private val colours = Vector(
    "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange", "紫色")
  private val nouns = Vector(
    "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse",
    "keyboard", "🦊")

  private def pick(words: Vector[String]) = words(random.below(words.size))
  private def label() = s"${pick(adjectives)} ${pick(colours)} ${pick(nouns)}"

  private def createRow() =
    val id = nextId
    nextId += 1
    Row(id, label())

  private def createRows(count: Int) = Vector.fill(count)(createRow())

  private def shuffled[A](items: Vector[A]): Vector[A] =
    val out = items.toBuffer
    for i <- items.indices.drop(1).reverse do
      val j = random.below(i + 1)
      val item = out(i)
      out(i) = out(j)
      out(j) = item
    out.toVector

  def sample[A](items: Vector[A], least: Int): Vector[A] =
    val all = shuffled(items)
    all.take(least + random.below(items.size - least + 1))

  private def updated(rows: Vector[Row]) = rows.zipWithIndex.map: (row, i) =>
    if i % 10 == 0 then Row(row.id, row.label + " !!!") else row

  private def editTenth(rows: Vector[Row]) =
    val out = rows.toBuffer
    for _ <- 0 until (rows.size + 9) / 10 do
      val index = random.below(rows.size)
      out(index) = Row(rows(index).id, label())
    out.toVector

  private def swapped(rows: Vector[Row]) =
    if rows.size < 2 then rows
    else
      val i = random.below(rows.size)
      val j = random.below(rows.size)
      rows.updated(i, rows(j)).updated(j, rows(i))

  private def inserted(rows: Vector[Row]) =
    rows.flatMap(row => if random.below(10) == 0 then Seq(createRow(), row) else Seq(row)) :+ createRow()

  def reduce(table: Table, action: Action): Table =
    val rows = table.rows
    val selected = table.selected
    action match
      case Action.Select(id) => Table(rows, id)
      case Action.Remove(id) => Table(rows.filter(_.id != id), selected)
      case Action.Run(command, count) => command match
          case Command.Create => Table(createRows(count), selected = 0)
          case Command.Append => Table(rows ++ createRows(count), selected)
          case Command.Update => Table(updated(rows), selected)
          case Command.Edit => Table(editTenth(rows), selected)
          case Command.Shuffle => Table(shuffled(rows), selected)
          case Command.Swap => Table(swapped(rows), selected)
          case Command.Insert => Table(inserted(rows), selected)
          case Command.Drop => Table(rows.filter(_ => random.below(10) != 0), selected)
          case Command.Reverse => Table(rows.reverse, selected)
          case Command.Clear => Table(Vector.empty, selected = 0)
