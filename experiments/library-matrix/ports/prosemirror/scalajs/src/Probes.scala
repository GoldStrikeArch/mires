package program

import prosemirror.*

import scala.collection.immutable.ArraySeq

/** The value as text, or the message of the exception that it ends with. */
def message(run: => Any): String =
  try run.toString
  catch case error: ProseMirrorException => error.getMessage

private def node(nodeType: String, fields: (String, Json)*) = Json.obj(("type" -> Json.Str(nodeType)) +: fields*)

private def step(id: String, fields: (String, Json)*) = Json.obj(("stepType" -> Json.Str(id)) +: fields*)

/** Invalid calls, slices and JSON. */
def probe(content: Content, doc: Node): ArraySeq[String] =
  import content.schema
  val size = doc.content.size
  val x = Json.Str("x")
  val p = schema.node("paragraph", content = Fragment.of(schema.text("a\"b\n😀")))
  val deep = Slice(Fragment.of(schema.node("blockquote", content = Fragment.of(p))), 2, 2)
  def edited(change: Transform => Unit) =
    val tr = Transform(doc)
    change(tr)
    tr.doc
  def readNode(json: Json) = message(Node.fromJson(schema, json))
  def readStep(json: Json) = message(Step.fromJson(schema, json))
  ArraySeq(
    message(schema.node("nope")),
    message(schema.text("")),
    message(schema.textType.create()),
    message(content.image.create()),
    message(content.image.create(Some(attrs("src" -> Json.Num(5))))),
    message(content.image.create(Some(attrs("src" -> Json.Str("/"), "alt" -> Json.Bool(false))))),
    message(schema.marks("comment").create(Some(attrs())).markType.name),
    message(schema.node("paragraph", content = Fragment.of(p))),
    message(
      schema.node("code_block", content = Fragment.from(ArraySeq(schema.text("x", ArraySeq(content.em)), schema.text("y"))))
    ),
    message(doc.resolve(size + 1)),
    message(doc.resolve(size)),
    message(doc.resolve(0).before),
    message(doc.resolve(0).after),
    message(doc.nodeAt(size + 3)),
    message(doc.replace(0, 0, deep)),
    message(doc.replace(0, 0, Slice(Fragment.of(p), 0, 1))),
    message(deep),
    message(deep.sameAs(Slice.fromJson(schema, Some(deep.toJson)))),
    message(Slice.maxOpen(deep.content)),
    message(edited(_.setBlockType(0, size, content.blockquote))),
    message(edited(_.setNodeMarkup(0, content.table))),
    message(edited(_.step(ReplaceStep(0, size, Slice.empty)))),
    readNode(Json.Null),
    readNode(node("text")),
    readNode(node("nope")),
    readNode(node("paragraph", "content" -> x)),
    readNode(node("paragraph", "marks" -> x)),
    readNode(node("text", "text" -> x, "marks" -> Json.Arr(List(node("nope"))))),
    readNode(node("heading", "attrs" -> Json.obj("level" -> Json.Str("1")))),
    readNode(
      node("heading", "attrs" -> Json.obj("level" -> Json.Num(4)), "content" -> Json.Arr(List(node("text", "text" -> x))))
    ),
    readStep(Json.obj()),
    readStep(step("nope")),
    readStep(step("replace", "from" -> Json.Str("1"), "to" -> Json.Num(2))),
    readStep(step("replaceAround", "from" -> Json.Num(1), "to" -> Json.Num(2))),
    readStep(step("addMark", "from" -> Json.Num(1))),
    readStep(step("attr", "pos" -> Json.Num(1))),
    readStep(step("markSet", "steps" -> Json.Arr(List(step("attr")))))
  )
