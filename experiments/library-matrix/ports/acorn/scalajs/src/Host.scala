// The JavaScript built-ins the port uses.

package acorn

import scala.scalajs.js

/** Whether the host accepts a literal that the validator accepted: it may know fewer flags and properties. */
def isHostRegExp(pattern: String, flags: String): Boolean =
  try
    js.RegExp(pattern, flags)
    true
  catch case _: js.JavaScriptException => false

/** Matches at exactly one index of a text and returns where the match ends. */
final class StickyPattern(source: String):
  private val regexp = js.RegExp(source, "y")

  def endOfMatch(input: String, index: Int): Option[Int] =
    regexp.lastIndex = index
    Option.when(regexp.test(input))(regexp.lastIndex)
