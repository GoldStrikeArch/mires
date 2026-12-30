package program

import prosemirror.*

import scala.collection.immutable.ArraySeq

private val Letters = "etaoinshrdlucmfwypvbgkjqxzéßя語"
private val Astral = Vector("😀", "🎉", "𝒳", "🦀")

def level(n: Int): Attrs = attrs("level" -> Json.Num(n))
def order(n: Int): Attrs = attrs("order" -> Json.Num(n))

/** Makes the random content of the program: `random` shapes it and `letters` fills in the text. */
final class Content(val schema: Schema, random: Mulberry32, letters: Mulberry32):
  val paragraph: NodeType = schema.nodeType("paragraph")
  val blockquote: NodeType = schema.nodeType("blockquote")
  val horizontalRule: NodeType = schema.nodeType("horizontal_rule")
  val heading: NodeType = schema.nodeType("heading")
  val codeBlock: NodeType = schema.nodeType("code_block")
  val image: NodeType = schema.nodeType("image")
  val orderedList: NodeType = schema.nodeType("ordered_list")
  val bulletList: NodeType = schema.nodeType("bullet_list")
  val listItem: NodeType = schema.nodeType("list_item")
  val table: NodeType = schema.nodeType("table")
  private val hardBreak = schema.nodeType("hard_break")
  private val tableRow = schema.nodeType("table_row")
  private val tableCell = schema.nodeType("table_cell")

  val em: Mark = schema.marks("em").create()
  val strong: Mark = schema.marks("strong").create()
  val code: Mark = schema.marks("code").create()
  def link(n: Int): Mark = schema.marks("link").create(Some(attrs("href" -> Json.Str(s"/${n % 7}"))))
  def comment(n: Int): Mark = schema.marks("comment").create(Some(attrs("id" -> Json.Num(n % 5))))

  def write(count: Int, lines: Boolean = false): String =
    val text = StringBuilder()
    for i <- 0 until count do
      if i % 6 == 5 then text.append(if lines && i % 4 == 1 then '\n' else ' ')
      else if (i + count) % 17 == 3 then text.append(Astral(letters.below(Astral.length)))
      else text.append(Letters(letters.below(Letters.length)))
    text.toString

  private def someMarks(n: Int): ArraySeq[Mark] = n match
    case 0 => ArraySeq(em)
    case 1 => ArraySeq(strong)
    case 2 => ArraySeq(strong, link(n))
    case 3 => ArraySeq(link(n))
    case 4 => ArraySeq(code)
    case 5 => ArraySeq(comment(1), comment(2))
    case _ => Mark.none

  def randomImage(): Node =
    val src = Json.Str(s"/${random.below(9)}")
    val alt = if random.below(2) == 1 then Json.Str(write(4)) else Json.Null
    image.create(Some(attrs("src" -> src, "alt" -> alt)))

  private def randomInline(): Node = random.below(12) match
    case 0 => randomImage()
    case 1 => hardBreak.create()
    case _ =>
      val text = write(2 + random.below(24))
      schema.text(text, someMarks(random.below(16)))

  private def node(nodeType: NodeType, attrs: Option[Attrs] = None)(content: Node*): Node =
    nodeType.createChecked(attrs, Fragment.from(content))

  private def list(count: Int)(make: => Node): Seq[Node] = ArraySeq.fill(count)(make)

  private def randomParagraph(): Node = node(paragraph)(list(1 + random.below(4))(randomInline())*)

  private def randomListItem(depth: Int): Node =
    val first = randomParagraph()
    if random.below(4) == 0 then node(listItem)(first, randomBlock(depth + 1)) else node(listItem)(first)

  private def randomTableRow(): Node = node(tableRow)(list(2)(node(tableCell)(randomParagraph()))*)

  private def randomBlock(depth: Int): Node = random.below(if depth < 2 then 12 else 6) match
    case 0 | 1 | 2 | 3 => randomParagraph()
    case 4 =>
      val attrs = level(1 + random.below(3))
      node(heading, Some(attrs))(schema.text(write(3 + random.below(12))))
    case 5 => node(codeBlock)(schema.text(write(8 + random.below(30), lines = true)))
    case 6 => node(horizontalRule)()
    case 7 => node(blockquote)(list(1 + random.below(2))(randomBlock(depth + 1))*)
    case 8 | 9 => node(bulletList)(list(1 + random.below(4))(randomListItem(depth))*)
    case 10 =>
      val attrs = order(1 + random.below(9))
      node(orderedList, Some(attrs))(list(1 + random.below(4))(randomListItem(depth))*)
    case _ => node(table)(list(1 + random.below(2))(randomTableRow())*)

  def document(blocks: Int): Node =
    if blocks == 0 then schema.topNodeType.createAndFill().get
    else node(schema.topNodeType)(list(blocks)(randomBlock(0))*)
