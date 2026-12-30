// The seeded program of libraries/excalidraw/program.mjs.

package program

import excalidraw.Element
import excalidraw.History
import excalidraw.Nonces
import excalidraw.Scene
import excalidraw.commonBounds
import kotlin.js.json

/** One input of the corpus. */
external interface Input {
    val seed: Int
    val shapes: Int
    val steps: Int
    val spread: Double
    val marquee: Double
    val moves: Int
    val prefix: String
    val weights: Array<Int>
    val detail: Boolean
}

/** In the order of the weights. */
private enum class Action {
    CLICK, MARQUEE, DRAG, RESIZE, ROTATE, GROUP, UNGROUP, REORDER, CREATE, RESTYLE, REMOVE, UNDO, REDO
}

private fun nextAction(random: Mulberry32, weights: Array<Int>, total: Int): Action {
    var rest = random.below(total)
    return Action.entries.first { action ->
        val weight = weights[action.ordinal]
        (rest < weight).also { rest -= weight }
    }
}

private fun perform(action: Action, editor: Editor, history: History): List<Element> {
    fun List<Element>.recorded() = also { history.record() }
    fun travelled(hasMoved: Boolean): List<Element> {
        if (!hasMoved) return emptyList()
        editor.clearSelection()
        return editor.scene.visible
    }
    val needsElement = action != Action.UNDO && action != Action.REDO && action != Action.CREATE
    if (needsElement && editor.scene.visible.isEmpty()) return emptyList()
    return when (action) {
        Action.CLICK -> editor.click()
        Action.MARQUEE -> editor.marquee()
        Action.DRAG -> editor.drag().recorded()
        Action.RESIZE -> editor.resize().recorded()
        Action.ROTATE -> editor.rotate().recorded()
        Action.GROUP -> editor.group().recorded()
        Action.UNGROUP -> editor.ungroup().recorded()
        Action.REORDER -> editor.reorder().recorded()
        Action.CREATE -> editor.create().recorded()
        Action.RESTYLE -> editor.restyle().recorded()
        Action.REMOVE -> editor.remove().recorded()
        Action.UNDO -> travelled(history.undo())
        Action.REDO -> travelled(history.redo())
    }
}

private fun describe(element: Element) = json(
    "id" to element.id,
    "type" to element.kind.name.lowercase(),
    "x" to element.x,
    "y" to element.y,
    "width" to element.width,
    "height" to element.height,
    "angle" to element.angle,
    "strokeColor" to element.strokeColor,
    "backgroundColor" to element.backgroundColor,
    "fillStyle" to element.fillStyle,
    "strokeWidth" to element.strokeWidth,
    "strokeStyle" to element.strokeStyle.name.lowercase(),
    "roughness" to element.roughness,
    "opacity" to element.opacity,
    "groupIds" to element.groupIds.toTypedArray(),
    "index" to element.index.orEmpty(),
    "seed" to element.seed,
    "version" to element.version,
    "versionNonce" to element.versionNonce,
    "roundness" to element.roundness.code,
    "isDeleted" to element.isDeleted,
    "points" to element.points.map { arrayOf(it.x, it.y) }.toTypedArray(),
)

fun runProgram(input: Input): Any {
    Nonces.reseed(input.seed)
    val random = Mulberry32(input.seed)
    val generator = Generator(random, input.prefix, input.spread)
    val scene = Scene(List(input.shapes) { generator.element() })
    val history = History(scene)
    val editor = Editor(scene, random, generator, input)
    val total = input.weights.sum()
    val counts = mutableListOf<Int>()
    val hashes = mutableListOf<Int>()
    repeat(input.steps) {
        val elements = perform(nextAction(random, input.weights, total), editor, history)
        counts += elements.size
        hashes += hashPlacements(elements)
    }
    val (minX, minY, maxX, maxY) = commonBounds(scene.visible)
    val output = json(
        "counts" to counts.toTypedArray(),
        "hashes" to hashes.toTypedArray(),
        "hash" to hashScene(scene.elements),
        "visible" to scene.visible.size,
        "bounds" to arrayOf(minX, minY, maxX, maxY),
        "history" to arrayOf(history.undoDepth, history.redoDepth),
    )
    if (input.detail) {
        output["elements"] = scene.elements.map(::describe).toTypedArray()
        output["selection"] = editor.selected.map { it.id }.toTypedArray()
    }
    return output
}
