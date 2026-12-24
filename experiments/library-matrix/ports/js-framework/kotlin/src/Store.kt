// The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
// `react-hooks` entry (libraries/js-framework/reference.mjs).
import kotlin.math.roundToInt

internal class Mulberry32(private var state: Int) {
    fun next(): Double {
        state += 0x6d2b79f5
        var t = (state xor (state ushr 15)) * (1 or state)
        t = (t + (t xor (t ushr 7)) * (61 or t)) xor t
        val bits = (t xor (t ushr 14)).toDouble()
        return (if (bits < 0.0) bits + 4294967296.0 else bits) / 4294967296.0
    }
}

private var generator = Mulberry32(0)
private var nextId = 1
private var rows = 1000

internal fun reset(seed: Int, firstId: Int, count: Int) {
    generator = Mulberry32(seed)
    nextId = firstId
    rows = count
}

private fun random(max: Int): Int = (generator.next() * 1000).roundToInt() % max

private val adjectives = arrayOf(
    "pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain", "quaint", "clean", "elegant",
    "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable", "important", "inexpensive", "cheap",
    "expensive", "fancy",
)
private val colours = arrayOf(
    "red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black", "orange",
)
private val nouns = arrayOf(
    "table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger", "pizza", "mouse",
    "keyboard",
)

internal class Row(val id: Int, val label: String)

internal class State(val data: Array<Row>, val selected: Int)

internal sealed class Action {
    object Run : Action()
    object RunLots : Action()
    object Add : Action()
    object Update : Action()
    object Clear : Action()
    object SwapRows : Action()
    class Remove(val id: Int) : Action()
    class Select(val id: Int) : Action()
}

private fun pick(words: Array<String>): String = words[random(words.size)]

private fun buildData(count: Int): Array<Row> =
    Array(count) { Row(nextId++, "${pick(adjectives)} ${pick(colours)} ${pick(nouns)}") }

internal val initialState = State(emptyArray(), 0)

internal fun reducer(state: State, action: Action): State {
    val data = state.data
    val selected = state.selected
    return when (action) {
        is Action.Run -> State(buildData(rows), 0)
        is Action.RunLots -> State(buildData(rows * 10), 0)
        is Action.Add -> State(data + buildData(rows), selected)
        is Action.Update -> {
            val newData = data.copyOf()
            for (i in newData.indices step 10) {
                val r = newData[i]
                newData[i] = Row(r.id, r.label + " !!!")
            }
            State(newData, selected)
        }
        is Action.Clear -> State(emptyArray(), 0)
        is Action.SwapRows -> {
            val newData = data.copyOf()
            if (data.size > rows - 2) {
                val d1 = newData[1]
                val d998 = newData[rows - 2]
                newData[1] = d998
                newData[rows - 2] = d1
            }
            State(newData, selected)
        }
        is Action.Remove -> {
            val index = data.indexOfFirst { it.id == action.id }
            State(data.copyOfRange(0, index) + data.copyOfRange(index + 1, data.size), selected)
        }
        is Action.Select -> State(data, action.id)
    }
}
