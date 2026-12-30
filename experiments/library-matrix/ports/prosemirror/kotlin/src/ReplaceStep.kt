package prosemirror

import kotlin.math.max

/** With `structure`, a step fails when it would overwrite content rather than only open and close tokens. */
class ReplaceStep(val from: Int, val to: Int, val slice: Slice, val structure: Boolean = false) : Step("replace") {
    override fun apply(doc: Node): StepResult {
        if (structure && contentBetween(doc, from, to)) {
            return StepResult.Failed("Structure replace would overwrite content")
        }
        return StepResult.fromReplace(doc, from, to, slice)
    }

    override fun getMap() = StepMap(listOf(from, to - from, slice.size))

    override fun invert(doc: Node) = ReplaceStep(from, from + slice.size, doc.slice(from, to))

    override fun map(mapping: Mappable): Step? {
        val end = mapping.mapResult(to, -1)
        val start = mapping.mapResult(from, 1)
        if (start.deletedAcross && end.deletedAcross) return null
        return ReplaceStep(start.pos, max(start.pos, end.pos), slice, structure)
    }

    override fun merge(other: Step): Step? {
        if (other !is ReplaceStep || other.structure || structure) return null
        if (from + slice.size == other.from && slice.openEnd == 0 && other.slice.openStart == 0) {
            return ReplaceStep(from, to + (other.to - other.from), join(slice, other.slice))
        }
        if (other.to == from && slice.openStart == 0 && other.slice.openEnd == 0) {
            return ReplaceStep(other.from, to, join(other.slice, slice))
        }
        return null
    }

    private fun join(before: Slice, after: Slice) =
        if (before.size + after.size == 0) Slice.empty
        else Slice(before.content.append(after.content), before.openStart, after.openEnd)

    override fun toJson() = json(
        "from" to JsonNumber(from),
        "to" to JsonNumber(to),
        "slice" to if (slice.size > 0) slice.toJson() else null,
        "structure" to if (structure) JsonBoolean(true) else null,
    )

    companion object {
        fun fromJson(schema: Schema, json: JsonObject) = ReplaceStep(
            json.int("from") ?: invalidStep("ReplaceStep"),
            json.int("to") ?: invalidStep("ReplaceStep"),
            Slice.fromJson(schema, json["slice"]),
            json["structure"] == JsonBoolean(true),
        )
    }
}

/** Replaces a range but keeps the part between `gapFrom` and `gapTo`, which moves to `insert` in the slice. */
class ReplaceAroundStep(
    val from: Int,
    val to: Int,
    val gapFrom: Int,
    val gapTo: Int,
    val slice: Slice,
    val insert: Int,
    val structure: Boolean = false,
) : Step("replaceAround") {
    override fun apply(doc: Node): StepResult {
        if (structure && (contentBetween(doc, from, gapFrom) || contentBetween(doc, gapTo, to))) {
            return StepResult.Failed("Structure gap-replace would overwrite content")
        }
        val gap = doc.slice(gapFrom, gapTo)
        if (gap.openStart > 0 || gap.openEnd > 0) return StepResult.Failed("Gap is not a flat range")
        val inserted = slice.insertAt(insert, gap.content) ?: return StepResult.Failed("Content does not fit in gap")
        return StepResult.fromReplace(doc, from, to, inserted)
    }

    override fun getMap() = StepMap(listOf(from, gapFrom - from, insert, gapTo, to - gapTo, slice.size - insert))

    override fun invert(doc: Node): Step {
        val gap = gapTo - gapFrom
        return ReplaceAroundStep(
            from, from + slice.size + gap, from + insert, from + insert + gap,
            doc.slice(from, to).removeBetween(gapFrom - from, gapTo - from), gapFrom - from, structure,
        )
    }

    override fun map(mapping: Mappable): Step? {
        val start = mapping.mapResult(from, 1)
        val end = mapping.mapResult(to, -1)
        val gapStart = if (from == gapFrom) start.pos else mapping.map(gapFrom, -1)
        val gapEnd = if (to == gapTo) end.pos else mapping.map(gapTo, 1)
        if ((start.deletedAcross && end.deletedAcross) || gapStart < start.pos || gapEnd > end.pos || gapStart > gapEnd) {
            return null
        }
        return ReplaceAroundStep(start.pos, end.pos, gapStart, gapEnd, slice, insert, structure)
    }

    override fun toJson() = json(
        "from" to JsonNumber(from),
        "to" to JsonNumber(to),
        "gapFrom" to JsonNumber(gapFrom),
        "gapTo" to JsonNumber(gapTo),
        "insert" to JsonNumber(insert),
        "slice" to if (slice.size > 0) slice.toJson() else null,
        "structure" to if (structure) JsonBoolean(true) else null,
    )

    companion object {
        fun fromJson(schema: Schema, json: JsonObject): Step {
            fun position(name: String) = json.int(name) ?: invalidStep("ReplaceAroundStep")
            return ReplaceAroundStep(
                position("from"), position("to"), position("gapFrom"), position("gapTo"),
                Slice.fromJson(schema, json["slice"]), position("insert"), json["structure"] == JsonBoolean(true),
            )
        }
    }
}

/** Whether there is more than closing and opening tokens between two positions. */
private fun contentBetween(doc: Node, from: Int, to: Int): Boolean {
    val start = doc.resolve(from)
    var distance = to - from
    var depth = start.depth
    while (distance > 0 && depth > 0 && start.indexAfter(depth) == start.node(depth).childCount) {
        depth--
        distance--
    }
    if (distance > 0) {
        var next = start.node(depth).maybeChild(start.indexAfter(depth))
        while (distance > 0) {
            if (next == null || next.isLeaf) return true
            next = next.firstChild
            distance--
        }
    }
    return false
}
