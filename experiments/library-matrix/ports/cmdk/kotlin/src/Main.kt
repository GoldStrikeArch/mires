/** The boundary: the input is a JS object, and a step's output is a JS array or a string. */
@file:OptIn(ExperimentalJsExport::class)

external interface Input {
    val seed: Int
    val salt: Int
    val commands: Int
    val groups: Int
    val distinct: Int
    val disabled: Int
    val blank: Boolean
    val pinned: Boolean
    val filter: String
    val filtering: Boolean
    val loop: Boolean
    val vim: Boolean
    val keyboardOnly: Boolean
    val controlled: Boolean
    val controlledSearch: Boolean
    val recall: Int
    val length: Int
    val steps: Int
    val script: Array<String>
    val stride: Int
    val detail: Boolean
}

private fun toJs(output: StepOutput): Any = when (output) {
    is Markup -> output.html
    is Row -> with(output) {
        arrayOf(
            op, typed, items, footer, selected, isActive, isEmpty, scrollTop, rendered, selects, changes, hash,
        )
    }
}

@JsExport
fun run(input: Input): Array<Any> = runProgram(input).map(::toJs).toTypedArray()
