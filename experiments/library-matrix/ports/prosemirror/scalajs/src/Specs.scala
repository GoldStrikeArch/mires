package program

import prosemirror.{AttributeSpec, Json, MarkSpec, NodeSpec}

import scala.collection.immutable.ListMap

private def number(default: Option[Int] = None) = AttributeSpec(default.map(Json.Num(_)), Some("number"))
private val requiredString = AttributeSpec(validate = Some("string"))
private val optionalString = AttributeSpec(Some(Json.Null), Some("string|null"))

val nodeSpecs: ListMap[String, NodeSpec] = ListMap(
  "doc" -> NodeSpec(content = "block+", attrs = ListMap("version" -> number(Some(0)))),
  "paragraph" -> NodeSpec(content = "inline*", group = "block"),
  "blockquote" -> NodeSpec(content = "block+", group = "block", defining = true),
  "horizontal_rule" -> NodeSpec(group = "block"),
  "heading" -> NodeSpec(
    content = "(text | image)*",
    group = "block",
    attrs = ListMap("level" -> number(Some(1))),
    defining = true
  ),
  "code_block" -> NodeSpec(content = "text*", marks = Some(""), group = "block", code = true, defining = true),
  "text" -> NodeSpec(group = "inline"),
  "image" -> NodeSpec(
    inline = true,
    group = "inline",
    attrs = ListMap("src" -> requiredString, "alt" -> optionalString)
  ),
  "hard_break" -> NodeSpec(inline = true, group = "inline", linebreakReplacement = true),
  "ordered_list" -> NodeSpec(content = "list_item+", group = "block", attrs = ListMap("order" -> number(Some(1)))),
  "bullet_list" -> NodeSpec(content = "list_item+", group = "block"),
  "list_item" -> NodeSpec(content = "paragraph block*", defining = true),
  "table" -> NodeSpec(content = "table_row+", group = "block", isolating = true),
  "table_row" -> NodeSpec(content = "table_cell{2,3}"),
  "table_cell" -> NodeSpec(content = "block+", isolating = true)
)

val markSpecs: ListMap[String, MarkSpec] = ListMap(
  "link" -> MarkSpec(attrs = ListMap("href" -> requiredString, "title" -> optionalString), inclusive = false),
  "em" -> MarkSpec(group = "format"),
  "strong" -> MarkSpec(group = "format"),
  "code" -> MarkSpec(excludes = Some("code format")),
  "comment" -> MarkSpec(attrs = ListMap("id" -> number()), excludes = Some(""), inclusive = false)
)
