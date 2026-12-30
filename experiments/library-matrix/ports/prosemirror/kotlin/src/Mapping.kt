package prosemirror

import kotlin.math.max
import kotlin.math.min

/** Maps positions through changes. With `assoc` below zero, a position stays before inserted content. */
interface Mappable {
    fun map(pos: Int, assoc: Int = 1): Int
    fun mapResult(pos: Int, assoc: Int = 1): MapResult
}

/** Where a position inside a replaced range was: enough to find it again in the inverse of the map. */
data class Recovery(val range: Int, val offset: Int)

private const val DELETED_BEFORE = 1
private const val DELETED_AFTER = 2
private const val DELETED_ACROSS = 4
private const val DELETED_SIDE = 8

class MapResult(val pos: Int, val deletion: Int, val recover: Recovery?) {
    val deleted get() = deletion and DELETED_SIDE > 0
    val deletedBefore get() = deletion and (DELETED_BEFORE or DELETED_ACROSS) > 0
    val deletedAfter get() = deletion and (DELETED_AFTER or DELETED_ACROSS) > 0
    val deletedAcross get() = deletion and DELETED_ACROSS > 0
}

/** The replaced ranges of a step: triples of a start, an old size and a new size. */
class StepMap(val ranges: List<Int>, val inverted: Boolean = false) : Mappable {
    private val oldIndex get() = if (inverted) 2 else 1
    private val newIndex get() = if (inverted) 1 else 2

    fun recover(recovery: Recovery): Int {
        var diff = 0
        if (!inverted) for (i in 0 until recovery.range) diff += ranges[i * 3 + 2] - ranges[i * 3 + 1]
        return ranges[recovery.range * 3] + diff + recovery.offset
    }

    override fun map(pos: Int, assoc: Int): Int {
        var diff = 0
        for (i in ranges.indices step 3) {
            val start = ranges[i] - if (inverted) diff else 0
            if (start > pos) break
            val oldSize = ranges[i + oldIndex]
            val newSize = ranges[i + newIndex]
            if (pos <= start + oldSize) return mapInRange(pos, assoc, start, oldSize, newSize, diff)
            diff += newSize - oldSize
        }
        return pos + diff
    }

    override fun mapResult(pos: Int, assoc: Int): MapResult {
        var diff = 0
        for (i in ranges.indices step 3) {
            val start = ranges[i] - if (inverted) diff else 0
            if (start > pos) break
            val oldSize = ranges[i + oldIndex]
            val newSize = ranges[i + newIndex]
            val end = start + oldSize
            if (pos <= end) {
                val recover = if (pos == (if (assoc < 0) start else end)) null else Recovery(i / 3, pos - start)
                var deletion = 0
                if (oldSize > 0) {
                    deletion = if (pos == start) DELETED_AFTER else if (pos == end) DELETED_BEFORE else DELETED_ACROSS
                    if (if (assoc < 0) pos != start else pos != end) deletion = deletion or DELETED_SIDE
                }
                return MapResult(mapInRange(pos, assoc, start, oldSize, newSize, diff), deletion, recover)
            }
            diff += newSize - oldSize
        }
        return MapResult(pos + diff, 0, null)
    }

    private fun mapInRange(pos: Int, assoc: Int, start: Int, oldSize: Int, newSize: Int, diff: Int): Int {
        val side = when {
            oldSize == 0 -> assoc
            pos == start -> -1
            pos == start + oldSize -> 1
            else -> assoc
        }
        return start + diff + if (side < 0) 0 else newSize
    }

    fun forEach(visit: (oldStart: Int, oldEnd: Int, newStart: Int, newEnd: Int) -> Unit) {
        var diff = 0
        for (i in ranges.indices step 3) {
            val oldStart = ranges[i] - if (inverted) diff else 0
            val newStart = ranges[i] + if (inverted) 0 else diff
            val oldSize = ranges[i + oldIndex]
            val newSize = ranges[i + newIndex]
            visit(oldStart, oldStart + oldSize, newStart, newStart + newSize)
            diff += newSize - oldSize
        }
    }

    fun invert() = StepMap(ranges, !inverted)

    /** One map with the effect of this one followed by `other`. */
    fun compose(other: StepMap): StepMap {
        if (ranges.isEmpty()) return other
        if (other.ranges.isEmpty()) return this
        val first = RangeCursor(this)
        val second = RangeCursor(other)
        val result = mutableListOf<Int>()
        while (!first.done || !second.done) {
            val from: Int
            var middleEnd: Int
            var deleted: Int
            var inserted: Int
            if (first.fromB < second.fromA) {
                from = first.fromA
                deleted = first.deleted
                inserted = first.inserted
                middleEnd = first.fromB + inserted
                first.advance()
            } else {
                from = second.fromA - first.offset
                deleted = second.deleted
                inserted = second.inserted
                middleEnd = second.fromA + deleted
                second.advance()
            }
            // Take in the ranges of both maps that touch the current one in the middle document.
            while (true) {
                if (first.fromB < second.fromA && first.fromB < middleEnd) {
                    val overlap = min(first.fromB + first.inserted, middleEnd) - first.fromB
                    deleted += first.deleted - overlap
                    inserted += first.inserted - overlap
                    middleEnd = max(middleEnd, first.fromB + first.inserted)
                    first.advance()
                } else if (second.fromA < middleEnd) {
                    val overlap = min(second.fromA + second.deleted, middleEnd) - second.fromA
                    deleted += second.deleted - overlap
                    inserted += second.inserted - overlap
                    middleEnd = max(middleEnd, second.fromA + second.deleted)
                    second.advance()
                } else {
                    break
                }
            }
            result.add(from)
            result.add(deleted)
            result.add(inserted)
        }
        return StepMap(result)
    }

    companion object {
        val empty = StepMap(emptyList())
    }
}

/** Walks the ranges of a map with their positions in the documents before (A) and after it (B). */
private class RangeCursor(private val map: StepMap) {
    var fromA = -1
        private set
    var fromB = -1
        private set
    var deleted = 0
        private set
    var inserted = 0
        private set
    var offset = 0
        private set
    private var i = 0

    val done get() = fromA == END

    init {
        advance()
    }

    fun advance() {
        offset += inserted - deleted
        val ranges = map.ranges
        if (i == ranges.size) {
            fromA = END
            fromB = END
            inserted = 0
            deleted = 0
        } else if (map.inverted) {
            fromB = ranges[i++]
            inserted = ranges[i++]
            deleted = ranges[i++]
            fromA = fromB - offset
        } else {
            fromA = ranges[i++]
            deleted = ranges[i++]
            inserted = ranges[i++]
            fromB = fromA + offset
        }
    }

    private companion object {
        const val END = 1_000_000_000
    }
}

/**
 * A pipeline of step maps. A mirror records that one map undoes another: a position deleted by the first
 * is then recovered at the second.
 */
class Mapping private constructor(
    private var stepMaps: MutableList<StepMap>,
    private var mirror: MutableList<Int>?,
    val from: Int,
    to: Int,
    /** False while the lists are shared with the mapping that this is a slice of. */
    private var ownData: Boolean,
) : Mappable {
    constructor() : this(mutableListOf(), null, 0, 0, true)

    var to = to
        private set

    val maps: List<StepMap> get() = stepMaps

    fun slice(from: Int, to: Int = maps.size) = Mapping(stepMaps, mirror, from, to, false)

    fun appendMap(map: StepMap, mirrors: Int? = null) {
        if (!ownData) {
            stepMaps = stepMaps.toMutableList()
            mirror = mirror?.toMutableList()
            ownData = true
        }
        stepMaps.add(map)
        to = stepMaps.size
        if (mirrors != null) setMirror(stepMaps.lastIndex, mirrors)
    }

    private fun getMirror(n: Int): Int? {
        val mirror = mirror ?: return null
        for (i in mirror.indices) if (mirror[i] == n) return mirror[if (i % 2 == 1) i - 1 else i + 1]
        return null
    }

    fun setMirror(n: Int, m: Int) {
        val mirror = mirror ?: mutableListOf<Int>().also { mirror = it }
        mirror.add(n)
        mirror.add(m)
    }

    fun appendMappingInverted(mapping: Mapping) {
        val totalSize = maps.size + (mapping.to - mapping.from)
        for (i in mapping.to - 1 downTo mapping.from) {
            val mirror = mapping.getMirror(i)
                ?.takeIf { it > i && it < mapping.to }
                ?.let { totalSize - (it - mapping.from) - 1 }
            appendMap(mapping.maps[i].invert(), mirror)
        }
    }

    fun invert() = Mapping().also { it.appendMappingInverted(this) }

    override fun map(pos: Int, assoc: Int): Int {
        if (mirror != null) return mapMirrored(pos, assoc).pos
        var current = pos
        for (i in from until to) current = stepMaps[i].map(current, assoc)
        return current
    }

    override fun mapResult(pos: Int, assoc: Int): MapResult = mapMirrored(pos, assoc)

    private fun mapMirrored(pos: Int, assoc: Int): MapResult {
        var current = pos
        var deletion = 0
        var i = from
        while (i < to) {
            val result = stepMaps[i].mapResult(current, assoc)
            val mirror = if (result.recover != null) getMirror(i) else null
            if (result.recover != null && mirror != null && mirror > i && mirror < to) {
                current = stepMaps[mirror].recover(result.recover)
                i = mirror + 1
                continue
            }
            deletion = deletion or result.deletion
            current = result.pos
            i++
        }
        return MapResult(current, deletion, null)
    }
}
