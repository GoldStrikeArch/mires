package prosemirror

/** Attribute values by name, in the order of the schema. */
typealias Attrs = Map<String, Json>

/** `validate` lists the allowed type names, separated by `|`. */
class AttributeSpec(val default: Json? = null, val validate: String? = null)

class NodeSpec(
    val content: String = "",
    val marks: String? = null,
    val group: String = "",
    val inline: Boolean = false,
    val atom: Boolean = false,
    val attrs: Map<String, AttributeSpec> = emptyMap(),
    val code: Boolean = false,
    val whitespace: Whitespace? = null,
    val definingAsContext: Boolean = false,
    val definingForContent: Boolean = false,
    val defining: Boolean = false,
    val isolating: Boolean = false,
    val linebreakReplacement: Boolean = false,
)

class MarkSpec(
    val attrs: Map<String, AttributeSpec> = emptyMap(),
    val inclusive: Boolean = true,
    val excludes: String? = null,
    val group: String = "",
)

enum class Whitespace { PRE, NORMAL }

class Attribute(private val typeName: String, private val name: String, spec: AttributeSpec) {
    val default: Json? = spec.default
    private val types: List<String>? = spec.validate?.split("|")

    val isRequired: Boolean get() = default == null

    fun validate(value: Json) {
        if (types != null && value.typeName !in types) {
            throw ValidationException(
                "Expected value of type ${types.joinToString(",")} for attribute $name on type $typeName, " +
                    "got ${value.typeName}",
            )
        }
    }
}

private fun initAttrs(typeName: String, specs: Map<String, AttributeSpec>): Map<String, Attribute> =
    specs.mapValues { (name, spec) -> Attribute(typeName, name, spec) }

/** The attributes that all nodes without attributes of their own share, or null if one is required. */
private fun defaultAttrs(attrs: Map<String, Attribute>): Attrs? {
    val defaults = linkedMapOf<String, Json>()
    for ((name, attr) in attrs) defaults[name] = attr.default ?: return null
    return defaults
}

private fun computeAttrs(attrs: Map<String, Attribute>, values: Attrs?): Attrs {
    val built = linkedMapOf<String, Json>()
    for ((name, attr) in attrs) {
        val given = if (values == null) JsonNull else values[name]
        if (given == null) {
            built[name] = attr.default ?: throw ProseMirrorException("No value supplied for attribute $name")
        } else {
            attr.validate(given)
            built[name] = given
        }
    }
    return built
}

class NodeType(val name: String, val schema: Schema, val spec: NodeSpec) {
    private val groups = if (spec.group.isEmpty()) emptyList() else spec.group.split(" ")
    val attrs = initAttrs(name, spec.attrs)
    val defaultAttrs: Attrs? = defaultAttrs(attrs)
    val isText = name == "text"
    val isBlock = !(spec.inline || isText)

    // The schema fills these in when all types exist.
    lateinit var contentMatch: ContentMatch
    var inlineContent = false

    /** The marks that the content can have, or null for all. */
    var markSet: List<MarkType>? = null

    val isInline: Boolean get() = !isBlock
    val isTextblock: Boolean get() = isBlock && inlineContent
    val isLeaf: Boolean get() = contentMatch === ContentMatch.empty
    val isAtom: Boolean get() = isLeaf || spec.atom
    val whitespace: Whitespace
        get() = spec.whitespace ?: if (spec.code) Whitespace.PRE else Whitespace.NORMAL
    val hasRequiredAttrs: Boolean get() = attrs.values.any { it.isRequired }

    /** Whether a node of this type can be made up to fill required content. */
    val isGeneratable: Boolean get() = !(isText || hasRequiredAttrs)

    fun isInGroup(group: String) = group in groups

    fun compatibleContent(other: NodeType) = this === other || contentMatch.compatible(other.contentMatch)

    private fun computeAttrs(attrs: Attrs?): Attrs =
        if (attrs == null && defaultAttrs != null) defaultAttrs else computeAttrs(this.attrs, attrs)

    fun create(attrs: Attrs? = null, content: Fragment = Fragment.empty, marks: List<Mark>? = null): Node {
        if (isText) throw ProseMirrorException("NodeType.create can't construct text nodes")
        return Node(this, computeAttrs(attrs), content, Mark.setFrom(marks))
    }

    fun createChecked(attrs: Attrs? = null, content: Fragment = Fragment.empty, marks: List<Mark>? = null): Node {
        checkContent(content)
        return Node(this, computeAttrs(attrs), content, Mark.setFrom(marks))
    }

    /** Like [create], but adds the nodes that are missing around `content`. Null if that is impossible. */
    fun createAndFill(attrs: Attrs? = null, content: Fragment = Fragment.empty, marks: List<Mark>? = null): Node? {
        val computed = computeAttrs(attrs)
        var filled = content
        if (filled.size > 0) {
            val before = contentMatch.fillBefore(filled) ?: return null
            filled = before.append(filled)
        }
        val after = contentMatch.matchFragment(filled)?.fillBefore(Fragment.empty, true) ?: return null
        return Node(this, computed, filled.append(after), Mark.setFrom(marks))
    }

    fun validContent(content: Fragment): Boolean {
        val result = contentMatch.matchFragment(content)
        return result != null && result.validEnd && content.content.all { allowsMarks(it.marks) }
    }

    fun checkContent(content: Fragment) {
        if (!validContent(content)) {
            throw ProseMirrorException("Invalid content for node $name: ${content.toString().take(50)}")
        }
    }

    fun allowsMarkType(type: MarkType) = markSet.let { it == null || type in it }

    fun allowsMarks(marks: List<Mark>) = markSet == null || marks.all { allowsMarkType(it.type) }

    fun allowedMarks(marks: List<Mark>): List<Mark> {
        if (markSet == null) return marks
        val allowed = marks.filter { allowsMarkType(it.type) }
        return if (allowed.size == marks.size) marks else allowed.ifEmpty { Mark.none }
    }
}

class MarkType(val name: String, val rank: Int, val spec: MarkSpec) {
    val attrs = initAttrs(name, spec.attrs)
    private val instance: Mark? = defaultAttrs(attrs)?.let { Mark(this, it) }
    lateinit var excluded: List<MarkType>

    fun create(attrs: Attrs? = null): Mark =
        if (attrs == null && instance != null) instance else Mark(this, computeAttrs(this.attrs, attrs))

    fun isInSet(set: List<Mark>): Mark? = set.find { it.type === this }

    fun excludes(other: MarkType) = other in excluded
}

class Schema(nodeSpecs: Map<String, NodeSpec>, markSpecs: Map<String, MarkSpec>, topNode: String = "doc") {
    val nodes: Map<String, NodeType> = nodeSpecs.mapValues { (name, spec) -> NodeType(name, this, spec) }
    val marks: Map<String, MarkType> =
        markSpecs.entries.withIndex().associate { (rank, entry) -> entry.key to MarkType(entry.key, rank, entry.value) }
    val topNodeType: NodeType = nodeType(topNode)
    val text: NodeType = nodeType("text")

    /** The inline leaf that stands for a line break in nodes that do not keep newlines. */
    val linebreakReplacement: NodeType?

    init {
        val matches = mutableMapOf<String, ContentMatch>()
        for (type in nodes.values) {
            type.contentMatch = matches.getOrPut(type.spec.content) { ContentMatch.parse(type.spec.content, nodes) }
            type.inlineContent = type.contentMatch.inlineContent
            val names = type.spec.marks
            type.markSet = when {
                names == "_" -> null
                !names.isNullOrEmpty() -> gatherMarks(names.split(" "))
                names == "" || !type.inlineContent -> emptyList()
                else -> null
            }
        }
        linebreakReplacement = nodes.values.find { it.spec.linebreakReplacement }
        for (type in marks.values) {
            val names = type.spec.excludes
            type.excluded = when {
                names == null -> listOf(type)
                names.isEmpty() -> emptyList()
                else -> gatherMarks(names.split(" "))
            }
        }
    }

    private fun gatherMarks(names: List<String>): List<MarkType> = names.flatMap { name ->
        marks[name]?.let { listOf(it) }
            ?: marks.values.filter { name == "_" || name in it.spec.group.split(" ") }
                .ifEmpty { throw ProseMirrorException("Unknown mark type: '$name'") }
    }

    fun node(name: String, attrs: Attrs? = null, content: Fragment = Fragment.empty): Node =
        nodeType(name).createChecked(attrs, content)

    fun text(text: String, marks: List<Mark>? = null): Node =
        TextNode(this.text, this.text.defaultAttrs!!, text, Mark.setFrom(marks))

    fun nodeType(name: String?): NodeType =
        nodes[name] ?: throw ProseMirrorException("Unknown node type: $name")
}
