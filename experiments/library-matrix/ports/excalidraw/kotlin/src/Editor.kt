package program

import excalidraw.*

private const val HIT_THRESHOLD = 10.0

private typealias Gesture = (List<Element>, ElementMap, Point, Point, Modifiers) -> Unit

/**
 * The pointer and menu actions of the editor over one scene, as in editor.mjs of the reference. Each
 * returns the elements it hit or changed.
 */
class Editor(
    val scene: Scene,
    private val random: Mulberry32,
    private val generator: Generator,
    private val input: Input,
) {
    private var selection = Selection()
    private var groups = 0

    val selected get() = selectedElements(scene.visible, selection.elementIds)

    fun clearSelection() = select(emptySet())

    fun click(): List<Element> {
        val point = pointNearElement()
        val hits = scene.visible.filter { isHit(it, point, HIT_THRESHOLD) }
        // A hit in the margin of the top element gives way to the one below it.
        val target =
            if (hits.size < 2 || isHit(hits.last(), point, HIT_THRESHOLD / 2)) hits.lastOrNull() else hits[hits.size - 2]
        val extend = random.isOneIn(3)
        if (target != null) select((if (extend) selection.elementIds else emptySet()) + target.id)
        else if (!extend) clearSelection()
        return hits
    }

    fun marquee(): List<Element> {
        val box = Element(
            id = "selection",
            kind = Kind.SELECTION,
            x = random.next() * input.spread,
            y = random.next() * input.spread,
            width = random.next() * input.marquee,
            height = random.next() * input.marquee,
        )
        select(idsOf(elementsInBox(scene.visible, box)))
        return selected
    }

    fun drag(): List<Element> {
        val elements = grab()
        val originals = originals()
        val gridSize = if (random.isOneIn(4)) 20.0 else null
        var offset = Point.ORIGIN
        repeat(input.moves) {
            offset += Point((random.next() - 0.5) * 80, (random.next() - 0.5) * 80)
            drag(scene, elements, originals, offset, gridSize)
        }
        return elements
    }

    fun resize(): List<Element> {
        val handle = random.pick(Handle.entries)
        return transform { elements, originals, pointer, _, modifiers ->
            resize(scene, elements, originals, handle, pointer, modifiers)
        }
    }

    fun rotate(): List<Element> = transform { elements, originals, pointer, center, modifiers ->
        rotate(scene, elements, originals, pointer, center, modifiers)
    }

    fun group(): List<Element> {
        val elements = grab()
        if (elements.size < 2 || isOneGroup(elements)) return emptyList()
        val groupId = "g${groups++}"
        val chosen = idsOf(elements)
        val grouped = scene.elements.map {
            if (it.id in chosen) it.with(Update(groupIds = it.groupIds + groupId)) else it
        }
        // The group takes the place of its highest element.
        val members = elementsInGroup(grouped, groupId)
        val last = grouped.indexOfLast { groupId in it.groupIds }
        val reordered = grouped.take(last).filter { groupId !in it.groupIds } + members + grouped.drop(last + 1)
        syncMovedIndices(reordered, toMap(members))
        scene.replaceAll(reordered)
        selection = selection.withGroup(groupId, scene.visible)
        return selected
    }

    fun ungroup(): List<Element> {
        if (selection.selectedGroups.isEmpty()) return emptyList()
        val elements = selected
        scene.replaceAll(
            scene.elements.map {
                val groupIds = it.groupIds.filterNot(selection::hasGroup)
                if (groupIds.size == it.groupIds.size) it else it.with(Update(groupIds = groupIds))
            },
        )
        select(selection.elementIds)
        return elements
    }

    fun reorder(): List<Element> {
        grab()
        // One step is the common case: it is the one that makes the indices longer.
        val next = when (random.below(6)) {
            0, 2 -> moveByOne(scene.elements, selection.elementIds, Direction.LEFT)
            1, 3 -> moveByOne(scene.elements, selection.elementIds, Direction.RIGHT)
            4 -> moveToEnd(scene.elements, selection.elementIds, Direction.LEFT)
            else -> moveToEnd(scene.elements, selection.elementIds, Direction.RIGHT)
        }
        scene.replaceAll(next)
        return selected
    }

    fun create(): List<Element> {
        val element = generator.element()
        val above = selected.firstOrNull()
        // Mostly right below the selection, which makes the indices longer; otherwise on top.
        if (above != null && !random.isOneIn(8)) scene.insert(element, scene.positionOf(above.id))
        else scene.insert(element)
        select(setOf(element.id))
        return listOf(element)
    }

    fun restyle(): List<Element> {
        grab()
        when (random.below(3)) {
            0 -> {
                val update = Update(backgroundColor = random.pick(BACKGROUND_COLORS))
                updateSelected { update }
            }
            1 -> {
                val update = Update(strokeWidth = 1 + random.below(4))
                updateSelected { update }
            }
            else -> {
                val isRound = random.isOneIn(2)
                updateSelected { Update(roundness = if (isRound) roundnessOf(it.kind) else Roundness.SHARP) }
            }
        }
        return selected
    }

    fun remove(): List<Element> {
        val elements = grab()
        updateSelected { Update(isDeleted = true) }
        clearSelection()
        return elements
    }

    private fun idsOf(elements: List<Element>) = elements.mapTo(mutableSetOf()) { it.id }

    private fun select(ids: Set<String>) {
        selection = selectElements(ids, scene.visible, selection)
    }

    /** The selection, or a click on some element when there is none. */
    private fun grab(): List<Element> {
        if (selected.isEmpty()) select(setOf(random.pick(scene.visible).id))
        return selected
    }

    /** What pointer down keeps for the length of a gesture. */
    private fun originals() = toMap(scene.visible.map { it.deepCopy() })

    private fun pointNearElement(): Point {
        val anywhere = Point(random.next() * input.spread, random.next() * input.spread)
        if (random.isOneIn(4)) return anywhere
        val near = random.pick(scene.visible)
        return Point(
            near.x + (random.next() * 1.2 - 0.1) * near.width,
            near.y + (random.next() * 1.2 - 0.1) * near.height,
        )
    }

    private fun transform(apply: Gesture): List<Element> {
        val elements = grab()
        val originals = originals()
        val center = commonBounds(elements).middle
        val modifiers = Modifiers(
            discreteAngle = random.isOneIn(4),
            fromCenter = random.isOneIn(4),
            keepRatio = random.isOneIn(3),
        )
        repeat(input.moves) {
            val pointer = center + Point((random.next() - 0.5) * 600, (random.next() - 0.5) * 600)
            apply(elements, originals, pointer, center, modifiers)
        }
        return elements
    }

    private fun isOneGroup(elements: List<Element>): Boolean {
        val groupId = selection.selectedGroups.singleOrNull() ?: return false
        val members = idsOf(elementsInGroup(scene.elements, groupId))
        return elements.all { it.id in members }
    }

    /** Replaces the selected elements by changed ones. */
    private fun updateSelected(change: (Element) -> Update) =
        scene.replaceAll(scene.elements.map { if (it.id in selection.elementIds) it.with(change(it)) else it })
}
