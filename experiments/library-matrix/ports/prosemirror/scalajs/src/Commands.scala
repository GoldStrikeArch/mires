package program

import prosemirror.*

import scala.collection.immutable.ArraySeq

/** The random choices of one edit. */
final case class Choice(from: Int, to: Int, span: Double, far: Double, pick: Int)

/** Never splits a surrogate pair, like the selections an editor gets from the browser. */
def settle(doc: Node, pos: Int): Int =
  val at = doc.resolve(pos)
  at.parent.maybeChild(at.index) match
    case Some(node: TextNode) if at.textOffset > 0 && node.text(at.textOffset).isLowSurrogate => pos - 1
    case _ => pos

def after(doc: Node, from: Int, distance: Double): Int = settle(doc, doc.content.size.min(from + distance.toInt))

def anywhere(doc: Node, at: Double): Int = settle(doc, (at * (doc.content.size + 1)).toInt)

/** What the user does. Each command edits the transform, or leaves it alone when it does not apply. */
final class Commands(content: Content):
  private val schema = content.schema

  // A text selection starts and ends in textblocks.
  private def copy(doc: Node, from: Int, to: Int, includeParents: Boolean): Slice =
    if doc.resolve(from).parent.inlineContent && doc.resolve(to).parent.inlineContent then
      doc.slice(from, to, includeParents)
    else Slice.empty

  def typeText(tr: Transform, choice: Choice): Unit =
    val from = tr.doc.resolve(choice.from)
    val text = content.write(1 + choice.pick % 20, from.parent.nodeType.spec.code)
    if from.parent.inlineContent then
      val end = if choice.pick % 4 != 0 then choice.from else choice.to
      tr.replaceWith(choice.from, end, schema.text(text, from.marks))
    else tr.insert(choice.from, content.paragraph.createChecked(content = Fragment.of(schema.text(text))))

  def backspace(tr: Transform, choice: Choice): Unit = tr.delete(choice.from, choice.to)

  def deleteRange(tr: Transform, choice: Choice): Unit =
    tr.deleteRange(choice.from, after(tr.doc, choice.to, choice.far * choice.far * 120))

  def toggleMark(tr: Transform, choice: Choice): Unit =
    import choice.{from, pick, to}
    def toggle(mark: Mark): Unit =
      if !tr.doc.rangeHasMark(from, to, mark.markType) then tr.addMark(from, to, mark)
      else tr.removeMark(from, to, if (pick & 64) != 0 then mark.markType else mark)
    pick % 6 match
      case 0 => toggle(content.link(pick))
      case 1 => toggle(content.comment(pick))
      case 2 => toggle(content.em)
      case 3 => toggle(content.strong)
      case 4 => toggle(content.code)
      case _ => tr.removeAllMarks(from, to)

  def split(tr: Transform, choice: Choice): Unit =
    val from = tr.doc.resolve(choice.from)
    val depth = 1 + choice.pick % 2
    val afterHeading = from.parentOffset == from.parent.content.size && (from.parent.nodeType eq content.heading)
    val typesAfter =
      if afterHeading then ArraySeq.fill(depth - 1)(None) :+ Some(NodeSpecifier(content.paragraph))
      else ArraySeq.empty[Option[NodeSpecifier]]
    if canSplit(tr.doc, choice.from, depth, typesAfter) then tr.split(choice.from, depth, typesAfter)

  def join(tr: Transform, choice: Choice): Unit =
    if choice.pick % 3 != 0 then
      joinPoint(tr.doc, choice.from, if (choice.pick & 8) != 0 then 1 else -1).foreach(tr.join(_))
    else
      val from = tr.doc.resolve(choice.from)
      if from.depth > 0 && canJoin(tr.doc, from.before) then tr.join(from.before)

  def wrap(tr: Transform, choice: Choice): Unit =
    for
      range <- tr.doc.resolve(choice.from).blockRange(tr.doc.resolve(choice.to))
      wrapping <- choice.pick % 3 match
        case 0 => findWrapping(range, content.blockquote)
        case 1 => findWrapping(range, content.bulletList)
        case _ => findWrapping(range, content.orderedList, Some(order(1 + choice.pick % 9)))
    do tr.wrap(range, wrapping)

  def lift(tr: Transform, choice: Choice): Unit =
    def inList(node: Node) = choice.pick % 4 != 0 || node.firstChild.exists(_.nodeType eq content.listItem)
    for
      range <- tr.doc.resolve(choice.from).blockRange(tr.doc.resolve(choice.to), inList)
      target <- liftTarget(range)
    do tr.lift(range, target)

  def setBlockType(tr: Transform, choice: Choice): Unit = choice.pick % 3 match
    case 0 => tr.setBlockType(choice.from, choice.to, content.paragraph)
    case 1 => tr.setBlockType(choice.from, choice.to, content.heading, Some(level(1 + choice.pick % 4)))
    case _ => tr.setBlockType(choice.from, choice.to, content.codeBlock)

  def paste(tr: Transform, choice: Choice): Unit =
    val start = anywhere(tr.doc, choice.far)
    val slice = copy(tr.doc, start, after(tr.doc, start, choice.span * 160), choice.pick % 8 == 0)
    if slice.size > 0 then
      if (choice.pick & 16) != 0 then tr.replace(choice.from, choice.to, slice)
      else tr.replaceRange(choice.from, choice.to, slice)

  def insertNode(tr: Transform, choice: Choice): Unit =
    val node = choice.pick % 4 match
      case 0 => content.horizontalRule.create()
      case 1 => content.randomImage()
      case 2 => content.table.createAndFill().get
      case _ => content.heading.createChecked(Some(level(2)), Fragment.of(schema.text(content.write(5))))
    tr.replaceRangeWith(choice.from, if (choice.pick & 16) != 0 then choice.to else choice.from, node)

  def setAttrs(tr: Transform, choice: Choice): Unit =
    val from = tr.doc.resolve(choice.from)
    val value = 1 + choice.pick % 9
    val found = (1 to from.depth).reverse.find { depth =>
      val nodeType = from.node(depth).nodeType
      (nodeType eq content.heading) || (nodeType eq content.orderedList)
    }
    found match
      case Some(depth) =>
        val isHeading = from.node(depth).nodeType eq content.heading
        if (choice.pick & 16) != 0 then
          tr.setNodeAttribute(from.before(depth), if isHeading then "level" else "order", Json.Num(value))
        else tr.setNodeMarkup(from.before(depth), if isHeading then content.paragraph else content.bulletList)
      case None if from.depth > 0 && (choice.pick & 32) != 0 =>
        tr.setNodeMarkup(from.before, content.heading, Some(level(value)))
      case None => tr.setDocAttribute("version", if (choice.pick & 64) != 0 then Json.Num(value) else Json.Str(s"x$value"))

  def nodeMark(tr: Transform, choice: Choice): Unit =
    var found = Option.empty[(Node, Int)]
    tr.doc.nodesBetween(choice.from, tr.doc.content.size.min(choice.from + 400)) { (node, pos, _) =>
      if found.isEmpty && pos >= choice.from && (node.nodeType eq content.image) then found = Some((node, pos))
      found.isEmpty
    }
    for (node, pos) <- found do
      val mark = if choice.pick % 3 != 0 then content.comment(choice.pick) else content.em
      if !mark.isInSet(node.marks) then tr.addNodeMark(pos, mark)
      else tr.removeNodeMark(pos, if (choice.pick & 64) != 0 then mark.markType else mark)

  def move(tr: Transform, choice: Choice): Unit =
    val slice = copy(tr.doc, choice.from, choice.to, includeParents = false)
    val target = anywhere(tr.doc, choice.far)
    if slice.size > 0 then
      val point = dropPoint(tr.doc, target, slice).getOrElse(target)
      tr.deleteRange(choice.from, choice.to)
      val pos = tr.mapping.map(point)
      if slice.openStart == 0 && slice.openEnd == 0 && slice.content.childCount == 1 then
        tr.replaceRangeWith(pos, pos, slice.content.child(0))
      else tr.replaceRange(pos, pos, slice)

  /** Steps that no command has checked, as a faulty or malicious peer would send them. */
  def raw(tr: Transform, choice: Choice): Unit =
    import choice.{from, pick, to}
    val structure = (pick & 16) != 0
    pick % 4 match
      case 0 =>
        val start = anywhere(tr.doc, choice.far)
        tr.step(ReplaceStep(from, to, tr.doc.slice(start, after(tr.doc, start, 30)), structure))
      case 1 =>
        val end = after(tr.doc, to, choice.far * 40)
        val slice = Slice(Fragment.of(content.blockquote.create()))
        tr.step(ReplaceAroundStep(from, end, from, to, slice, 1, structure))
      case 2 => tr.split(from, tr.doc.resolve(from).depth.min(1 + (pick >> 4) % 3))
      case _ =>
        val applies = tr.doc.nodeAt(from).forall(node => node.isInstanceOf[TextNode] || (node.nodeType eq content.heading))
        if applies then tr.setNodeAttribute(from, "level", Json.Str("x"))
