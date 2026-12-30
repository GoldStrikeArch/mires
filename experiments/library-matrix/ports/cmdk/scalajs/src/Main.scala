package cmdk

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel
import scala.scalajs.js.JSConverters.*

/** The boundary: the input is a JS object, and a step's output is a JS array or a string. */
trait Input extends js.Object:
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
  val script: js.Array[String]
  val stride: Int
  val detail: Boolean

private def toJs(output: StepOutput): js.Any = output match
  case StepOutput.Html(html) => html
  case row: StepOutput.Row =>
    js.Array[js.Any](
      row.op,
      row.typed,
      row.items,
      row.footer,
      row.selected.orNull,
      row.isActive,
      row.isEmpty,
      row.scrollTop,
      row.rendered,
      row.selects,
      row.changes,
      row.hash
    )

@JSExportTopLevel("run")
def run(input: Input): js.Array[js.Any] = Program.run(input).map(toJs).toJSArray
