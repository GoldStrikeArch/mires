import prosemirror.Attrs
import prosemirror.Fragment
import prosemirror.JsonNull
import prosemirror.JsonNumber
import prosemirror.JsonString
import prosemirror.Mark
import prosemirror.MarkType
import prosemirror.Node
import prosemirror.NodeType
import prosemirror.Schema

private const val LETTERS = "etaoinshrdlucmfwypvbgkjqxzéßя語"
private val ASTRAL = listOf("😀", "🎉", "𝒳", "🦀")

/** Makes the random content of the program: `random` shapes it and `letters` fills in the text. */
class Content(val schema: Schema, private val random: Mulberry32, private val letters: Mulberry32) {
    val paragraph = schema.nodeType("paragraph")
    val blockquote = schema.nodeType("blockquote")
    val horizontalRule = schema.nodeType("horizontal_rule")
    val heading = schema.nodeType("heading")
    val codeBlock = schema.nodeType("code_block")
    val image = schema.nodeType("image")
    val orderedList = schema.nodeType("ordered_list")
    val bulletList = schema.nodeType("bullet_list")
    val listItem = schema.nodeType("list_item")
    val table = schema.nodeType("table")
    private val hardBreak = schema.nodeType("hard_break")
    private val tableRow = schema.nodeType("table_row")
    private val tableCell = schema.nodeType("table_cell")

    private val linkType = schema.marks.getValue("link")
    private val commentType = schema.marks.getValue("comment")
    val em: Mark = schema.marks.getValue("em").create()
    val strong: Mark = schema.marks.getValue("strong").create()
    val code: Mark = schema.marks.getValue("code").create()

    fun link(n: Int): Mark = linkType.create(mapOf("href" to JsonString("/${n % 7}")))

    fun comment(n: Int): Mark = commentType.create(mapOf("id" to JsonNumber(n % 5)))

    fun level(n: Int): Attrs = mapOf("level" to JsonNumber(n))

    fun order(n: Int): Attrs = mapOf("order" to JsonNumber(n))

    fun write(count: Int, lines: Boolean = false): String = buildString {
        for (i in 0 until count) {
            when {
                i % 6 == 5 -> append(if (lines && i % 4 == 1) '\n' else ' ')
                (i + count) % 17 == 3 -> append(ASTRAL[letters.below(ASTRAL.size)])
                else -> append(LETTERS[letters.below(LETTERS.length)])
            }
        }
    }

    private fun someMarks(n: Int): List<Mark> = when (n) {
        0 -> listOf(em)
        1 -> listOf(strong)
        2 -> listOf(strong, link(n))
        3 -> listOf(link(n))
        4 -> listOf(code)
        5 -> listOf(comment(1), comment(2))
        else -> emptyList()
    }

    fun randomImage(): Node {
        val src = JsonString("/${random.below(9)}")
        val alt = if (random.below(2) == 1) JsonString(write(4)) else JsonNull
        return image.create(mapOf("src" to src, "alt" to alt))
    }

    private fun inline(count: Int): List<Node> = List(count) {
        when (random.below(12)) {
            0 -> randomImage()
            1 -> hardBreak.create()
            else -> {
                val text = write(2 + random.below(24))
                schema.text(text, someMarks(random.below(16)))
            }
        }
    }

    private fun randomParagraph() = paragraph.of(inline(1 + random.below(4)))

    private fun randomListItem(depth: Int): Node {
        val first = randomParagraph()
        return listItem.of(if (random.below(4) == 0) listOf(first, block(depth + 1)) else listOf(first))
    }

    private fun NodeType.of(content: List<Node>, attrs: Attrs? = null) = createChecked(attrs, Fragment.from(content))

    private fun block(depth: Int): Node = when (random.below(if (depth < 2) 12 else 6)) {
        in 0..3 -> randomParagraph()
        4 -> {
            val level = level(1 + random.below(3))
            heading.of(listOf(schema.text(write(3 + random.below(12)))), level)
        }
        5 -> codeBlock.of(listOf(schema.text(write(8 + random.below(30), lines = true))))
        6 -> horizontalRule.of(emptyList())
        7 -> blockquote.of(List(1 + random.below(2)) { block(depth + 1) })
        8, 9 -> bulletList.of(List(1 + random.below(4)) { randomListItem(depth) })
        10 -> {
            val order = order(1 + random.below(9))
            orderedList.of(List(1 + random.below(4)) { randomListItem(depth) }, order)
        }
        else -> table.of(
            List(1 + random.below(2)) { tableRow.of(List(2) { tableCell.of(listOf(randomParagraph())) }) },
        )
    }

    fun document(blocks: Int): Node =
        if (blocks > 0) schema.topNodeType.of(List(blocks) { block(0) }) else schema.topNodeType.createAndFill()!!
}
