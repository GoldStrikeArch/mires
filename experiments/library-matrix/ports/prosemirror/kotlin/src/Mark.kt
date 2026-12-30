package prosemirror

/** A piece of information that is attached to a node, such as emphasis or a link. */
class Mark(val type: MarkType, val attrs: Attrs) {
    /** The set with this mark added, in the order of the schema and without the marks it excludes. */
    fun addToSet(set: List<Mark>): List<Mark> {
        var copy: MutableList<Mark>? = null
        var placed = false
        for ((i, other) in set.withIndex()) {
            if (eq(other)) return set
            if (type.excludes(other.type)) {
                if (copy == null) copy = set.subList(0, i).toMutableList()
            } else if (other.type.excludes(type)) {
                return set
            } else {
                if (!placed && other.type.rank > type.rank) {
                    if (copy == null) copy = set.subList(0, i).toMutableList()
                    copy.add(this)
                    placed = true
                }
                copy?.add(other)
            }
        }
        val result = copy ?: set.toMutableList()
        if (!placed) result.add(this)
        return result
    }

    fun removeFromSet(set: List<Mark>): List<Mark> {
        val index = set.indexOfFirst { eq(it) }
        return if (index < 0) set else set.subList(0, index) + set.subList(index + 1, set.size)
    }

    fun isInSet(set: List<Mark>) = set.any { eq(it) }

    fun eq(other: Mark) = this === other || (type === other.type && attrs == other.attrs)

    fun toJson(): Json {
        val json = linkedMapOf<String, Json>("type" to JsonString(type.name))
        if (attrs.isNotEmpty()) json["attrs"] = JsonObject(attrs)
        return JsonObject(json)
    }

    companion object {
        val none: List<Mark> = emptyList()

        fun fromJson(schema: Schema, json: Json?): Mark {
            if (json !is JsonObject) throw ProseMirrorException("Invalid input for Mark.fromJSON")
            val name = json.string("type")
            val type = schema.marks[name] ?: throw ProseMirrorException("There is no mark type $name in this schema")
            return type.create((json["attrs"] as? JsonObject)?.fields)
        }

        fun sameSet(a: List<Mark>, b: List<Mark>): Boolean =
            a === b || (a.size == b.size && a.indices.all { a[it].eq(b[it]) })

        fun setFrom(marks: List<Mark>?): List<Mark> =
            if (marks.isNullOrEmpty()) none else marks.sortedBy { it.type.rank }
    }
}
