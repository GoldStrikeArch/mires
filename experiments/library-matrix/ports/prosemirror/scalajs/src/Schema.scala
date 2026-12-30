package prosemirror

import scala.collection.immutable.{ArraySeq, ListMap}
import scala.collection.mutable

/** `validate` lists the allowed type names, separated by `|`. */
final case class AttributeSpec(default: Option[Json] = None, validate: Option[String] = None)

enum Whitespace:
  case Pre, Normal

final case class NodeSpec(
    content: String = "",
    marks: Option[String] = None,
    group: String = "",
    inline: Boolean = false,
    atom: Boolean = false,
    attrs: ListMap[String, AttributeSpec] = ListMap.empty,
    code: Boolean = false,
    whitespace: Option[Whitespace] = None,
    definingAsContext: Boolean = false,
    definingForContent: Boolean = false,
    defining: Boolean = false,
    isolating: Boolean = false,
    linebreakReplacement: Boolean = false
)

final case class MarkSpec(
    attrs: ListMap[String, AttributeSpec] = ListMap.empty,
    inclusive: Boolean = true,
    excludes: Option[String] = None,
    group: String = ""
)

/** The attributes that a type of node or mark has. */
final class Attributes(typeName: String, specs: ListMap[String, AttributeSpec]):
  private val types = specs.flatMap((name, spec) => spec.validate.map(name -> _.split('|')))

  def hasRequired: Boolean = specs.values.exists(_.default.isEmpty)

  /** What all nodes without attributes of their own share, or nothing if an attribute is required. */
  val defaults: Option[Attrs] =
    Option.when(!hasRequired)(specs.flatMap((name, spec) => spec.default.map(name -> _)))

  private def validate(name: String, value: Json): Unit =
    for types <- types.get(name) if !types.contains(value.typeName) do
      throw ValidationException(
        s"Expected value of type ${types.mkString(",")} for attribute $name on type $typeName, got ${value.typeName}"
      )

  def compute(values: Option[Attrs]): Attrs =
    if values.isEmpty && defaults.isDefined then defaults.get
    else
      specs.map { (name, spec) =>
        val value = values.fold(Some(Json.Null))(_.get(name)) match
          case Some(given_) =>
            validate(name, given_)
            given_
          case None => spec.default.getOrElse(fail(s"No value supplied for attribute $name"))
        name -> value
      }

  def check(kind: String, values: Attrs): Unit =
    for name <- values.keys if !specs.contains(name) do
      fail(s"Unsupported attribute $name for $kind of type $typeName")
    for name <- specs.keys do validate(name, values.getOrElse(name, Json.Null))

final class NodeType(val name: String, val schema: Schema, val spec: NodeSpec):
  private val groups = spec.group.split(' ')
  val attrs: Attributes = Attributes(name, spec.attrs)
  val isText: Boolean = name == "text"
  val isBlock: Boolean = !(spec.inline || isText)

  // The schema fills these in when all types exist.
  private[prosemirror] var contentMatch: ContentMatch = ContentMatch.empty
  private[prosemirror] var inlineContent: Boolean = false

  /** The marks that the content can have, or nothing if it can have all. */
  private[prosemirror] var markSet: Option[ArraySeq[MarkType]] = None

  def isInline: Boolean = !isBlock
  def isTextblock: Boolean = isBlock && inlineContent
  def isLeaf: Boolean = contentMatch eq ContentMatch.empty
  def isAtom: Boolean = isLeaf || spec.atom
  def whitespace: Whitespace = spec.whitespace.getOrElse(if spec.code then Whitespace.Pre else Whitespace.Normal)
  def hasRequiredAttrs: Boolean = attrs.hasRequired
  def defaultAttrs: Option[Attrs] = attrs.defaults

  /** Whether a node of this type can be made up to fill required content. */
  def isGeneratable: Boolean = !(isText || hasRequiredAttrs)

  def isInGroup(group: String): Boolean = groups.contains(group)

  def compatibleContent(other: NodeType): Boolean = (this eq other) || contentMatch.compatible(other.contentMatch)

  def create(attrs: Option[Attrs] = None, content: Fragment = Fragment.empty, marks: ArraySeq[Mark] = Mark.none): Node =
    if isText then fail("NodeType.create can't construct text nodes")
    Node(this, this.attrs.compute(attrs), content, Mark.setFrom(marks))

  def createChecked(attrs: Option[Attrs] = None, content: Fragment = Fragment.empty): Node =
    checkContent(content)
    Node(this, this.attrs.compute(attrs), content, Mark.none)

  /** Like [[create]], but adds the nodes that are missing around `content`, if that is possible. */
  def createAndFill(attrs: Option[Attrs] = None, content: Fragment = Fragment.empty): Option[Node] =
    val computed = this.attrs.compute(attrs)
    for
      before <- if content.size > 0 then contentMatch.fillBefore(content) else Some(content)
      filled = before.append(content)
      end <- contentMatch.matchFragment(filled)
      after <- end.fillBefore(Fragment.empty, toEnd = true)
    yield Node(this, computed, filled.append(after), Mark.none)

  def validContent(content: Fragment): Boolean =
    contentMatch.matchFragment(content).exists(_.validEnd) && content.nodes.forall(node => allowsMarks(node.marks))

  def checkContent(content: Fragment): Unit =
    if !validContent(content) then fail(s"Invalid content for node $name: ${content.toString.take(50)}")

  def allowsMarkType(markType: MarkType): Boolean = markSet.forall(_.contains(markType))

  def allowsMarks(marks: ArraySeq[Mark]): Boolean = markSet.isEmpty || marks.forall(mark => allowsMarkType(mark.markType))

  def allowedMarks(marks: ArraySeq[Mark]): ArraySeq[Mark] =
    if allowsMarks(marks) then marks else marks.filter(mark => allowsMarkType(mark.markType))

final class MarkType(val name: String, val rank: Int, val spec: MarkSpec):
  val attrs: Attributes = Attributes(name, spec.attrs)
  private val instance = attrs.defaults.map(Mark(this, _))

  // The schema fills this in when all types exist.
  private[prosemirror] var excluded: ArraySeq[MarkType] = ArraySeq.empty

  def create(attrs: Option[Attrs] = None): Mark = instance match
    case Some(instance) if attrs.isEmpty => instance
    case _ => Mark(this, this.attrs.compute(attrs))

  def isInSet(set: ArraySeq[Mark]): Boolean = set.exists(_.markType eq this)

  def excludes(other: MarkType): Boolean = excluded.contains(other)

final class Schema(nodeSpecs: ListMap[String, NodeSpec], markSpecs: ListMap[String, MarkSpec]):
  val nodes: ListMap[String, NodeType] = nodeSpecs.map((name, spec) => name -> NodeType(name, this, spec))
  val marks: ListMap[String, MarkType] = ListMap.from(
    for ((name, spec), rank) <- markSpecs.zipWithIndex yield name -> MarkType(name, rank, spec)
  )
  val topNodeType: NodeType = nodeType("doc")
  val textType: NodeType = nodeType("text")

  /** The inline leaf that stands for a line break in nodes that do not keep newlines. */
  val linebreakReplacement: Option[NodeType] = nodes.values.find(_.spec.linebreakReplacement)

  // Types with the same content share its automaton.
  private val contentMatches =
    nodes.values.map(_.spec.content).toSeq.distinct.map(source => source -> ContentMatch.parse(source, nodes)).toMap
  for nodeType <- nodes.values do
    nodeType.contentMatch = contentMatches(nodeType.spec.content)
    nodeType.inlineContent = nodeType.contentMatch.inlineContent
    nodeType.markSet = nodeType.spec.marks match
      case Some("_") => None
      case Some("") => Some(ArraySeq.empty)
      case Some(names) => Some(gatherMarks(names))
      case None => Option.when(!nodeType.inlineContent)(ArraySeq.empty)
  for markType <- marks.values do
    markType.excluded = markType.spec.excludes match
      case None => ArraySeq(markType)
      case Some("") => ArraySeq.empty
      case Some(names) => gatherMarks(names)

  private def gatherMarks(names: String): ArraySeq[MarkType] =
    val found = mutable.ArrayBuffer.empty[MarkType]
    for name <- names.split(' ') do
      marks.get(name) match
        case Some(markType) => found += markType
        case None =>
          val known = found.length
          for markType <- marks.values if name == "_" || markType.spec.group.split(' ').contains(name) do
            found += markType
          if found.length == known then fail(s"Unknown mark type: '$name'")
    found.to(ArraySeq)

  def node(name: String, attrs: Option[Attrs] = None, content: Fragment = Fragment.empty): Node =
    nodeType(name).createChecked(attrs, content)

  def text(text: String, marks: ArraySeq[Mark] = Mark.none): TextNode =
    TextNode(textType, textType.attrs.compute(None), text, Mark.setFrom(marks))

  def nodeType(name: String): NodeType = nodes.getOrElse(name, fail(s"Unknown node type: $name"))
