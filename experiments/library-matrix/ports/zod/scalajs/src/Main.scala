// Zod 4.6.7's core parsing. `run` does what libraries/zod/program.mjs does; it is a native ES module export.

package zod

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native
trait Input extends js.Object:
  val schema: Description = js.native
  val defs: js.UndefOr[js.Dictionary[Description]] = js.native
  val values: js.Array[js.Any] = js.native
  val repeat: js.UndefOr[Int] = js.native
  val salt: js.UndefOr[Int] = js.native
  val detail: js.UndefOr[Boolean] = js.native

object Main:
  @JSExportTopLevel("run")
  def run(input: Input): js.Dictionary[js.Any] =
    val schema = Builder(input.defs.getOrElse(js.Dictionary.empty)).build(input.schema)
    val detail = input.detail.getOrElse(false)
    val results = js.Array[js.Any]()
    var valid, invalid, issueCount = 0
    var data = Digest.mix(-2128831035, input.salt.getOrElse(0))
    var errors = data
    for
      _ <- 0 until input.repeat.getOrElse(1)
      value <- input.values
    do
      schema.safeParse(value) match
        case Right(value) =>
          valid += 1
          data = Digest.mixValue(data, value)
          if detail then results.push(Report.success(value))
        case Left(issues) =>
          invalid += 1
          issueCount += issues.length
          errors = Digest.mixIssues(errors, issues)
          if detail then results.push(Report.failure(issues))
    val summary = js.Dictionary[js.Any](
      "valid" -> valid,
      "invalid" -> invalid,
      "issues" -> issueCount,
      "data" -> data,
      "errors" -> errors,
    )
    if detail then summary("results") = results
    summary
