// Entry of the Kotlin port.

import program.Input
import program.runProgram

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Any = runProgram(input)
