import prosemirror.AttributeSpec
import prosemirror.JsonNull
import prosemirror.JsonNumber
import prosemirror.MarkSpec
import prosemirror.NodeSpec

private fun number(default: Int? = null) = AttributeSpec(default?.let(::JsonNumber), "number")

private val requiredString = AttributeSpec(validate = "string")
private val optionalString = AttributeSpec(JsonNull, "string|null")

val nodeSpecs: Map<String, NodeSpec> = linkedMapOf(
    "doc" to NodeSpec(content = "block+", attrs = mapOf("version" to number(0))),
    "paragraph" to NodeSpec(content = "inline*", group = "block"),
    "blockquote" to NodeSpec(content = "block+", group = "block", defining = true),
    "horizontal_rule" to NodeSpec(group = "block"),
    "heading" to NodeSpec(
        content = "(text | image)*", group = "block", attrs = mapOf("level" to number(1)), defining = true,
    ),
    "code_block" to NodeSpec(content = "text*", marks = "", group = "block", code = true, defining = true),
    "text" to NodeSpec(group = "inline"),
    "image" to NodeSpec(
        inline = true, group = "inline", attrs = linkedMapOf("src" to requiredString, "alt" to optionalString),
    ),
    "hard_break" to NodeSpec(inline = true, group = "inline", linebreakReplacement = true),
    "ordered_list" to NodeSpec(content = "list_item+", group = "block", attrs = mapOf("order" to number(1))),
    "bullet_list" to NodeSpec(content = "list_item+", group = "block"),
    "list_item" to NodeSpec(content = "paragraph block*", defining = true),
    "table" to NodeSpec(content = "table_row+", group = "block", isolating = true),
    "table_row" to NodeSpec(content = "table_cell{2,3}"),
    "table_cell" to NodeSpec(content = "block+", isolating = true),
)

val markSpecs: Map<String, MarkSpec> = linkedMapOf(
    "link" to MarkSpec(attrs = linkedMapOf("href" to requiredString, "title" to optionalString), inclusive = false),
    "em" to MarkSpec(group = "format"),
    "strong" to MarkSpec(group = "format"),
    "code" to MarkSpec(excludes = "code format"),
    "comment" to MarkSpec(attrs = mapOf("id" to number()), excludes = "", inclusive = false),
)
