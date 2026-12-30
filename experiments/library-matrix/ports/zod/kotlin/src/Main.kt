// Zod 4.6.7's core parsing. `run` does what libraries/zod/program.mjs does; it is a native ES module export through
// @JsExport.

import zod.Builder
import zod.Description
import zod.Digest
import zod.Fields
import zod.Report
import zod.push
import zod.set

external interface Input {
    val schema: Description
    val defs: Fields?
    val values: Array<Any?>
    val repeat: Int?
    val salt: Int?
    val detail: Boolean?
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Fields {
    val schema = Builder(input.defs).build(input.schema)
    val detail = input.detail ?: false
    val results = emptyArray<Any?>()
    var valid = 0
    var invalid = 0
    var issueCount = 0
    var data = Digest.mix(-2128831035, input.salt ?: 0)
    var errors = data
    repeat(input.repeat ?: 1) {
        for (value in input.values) {
            val result = schema.safeParse(value)
            if (result.hasIssues) {
                val issues = result.finish()
                invalid++
                issueCount += issues.size
                errors = Digest.mixIssues(errors, issues)
                if (detail) results.push(Report.failure(issues))
            } else {
                valid++
                data = Digest.mixValue(data, result.value)
                if (detail) results.push(Report.success(result.value))
            }
        }
    }
    val summary = Report.record(
        "valid" to valid,
        "invalid" to invalid,
        "issues" to issueCount,
        "data" to data,
        "errors" to errors,
    )
    if (detail) summary["results"] = results
    return summary
}
