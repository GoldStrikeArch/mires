package zod

import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js
import scala.scalajs.js.JSStringOps.*

/** The user-written functions of libraries/zod/functions.mjs. */
object Functions:
  def unknown(kind: String, name: String): Nothing = throw IllegalArgumentException(s"unknown $kind $name")

  def transform(name: String)(value: js.Any, payload: Payload): js.Any = (name, value: Any) match
    case ("size", text: String) => text.length
    case ("size", Items(items)) => items.length
    case ("cents", amount: Double) => js.Math.round(amount * 100)
    case ("upper", text: String) => text.toUpperCase
    case ("split", text: String) => text.jsSplit(",")
    case ("wrap", _) => js.Dictionary("value" -> value)
    case ("fullName", Fields(person)) => s"${asText(person("first"))} ${asText(person("last"))}"
    case ("toNumber", _) => toNumber(value, payload)
    case _ => unknown("transform", name)

  private def toNumber(value: js.Any, payload: Payload): js.Any =
    val number = asNumber(value)
    if !number.isNaN then number
    else
      payload.fail(Issue(Details.Custom, value, path = Some(ArrayBuffer.empty), message = Some("Not a number")))
      undefined

  def refinement(name: String)(value: js.Any): Boolean = (name, value: Any) match
    case ("even", number: Double) => number % 2 == 0
    case ("noSpaces", text: String) => !text.contains(" ")
    case ("passwordsMatch", Fields(form)) => js.special.strictEquals(form("password"), form("confirm"))
    case ("endAfterStart", Fields(range)) => asNumber(range("end")) >= asNumber(range("start"))
    case ("notEmpty", Fields(fields)) => fields.fieldNames.nonEmpty
    case ("notEmpty", Items(items)) => items.nonEmpty
    case _ => unknown("refinement", name)

  def superRefinement(name: String)(value: js.Any, addIssue: AddIssue): Unit = (name, value) match
    case ("uniqueItems", Items(items)) =>
      for index <- 0 until items.length if items.indexOf(items(index)) < index do
        addIssue(index.toDouble, s"Duplicate item at $index")
    case ("totalMatches", Fields(order)) => totalMatches(order, addIssue)
    case _ => unknown("super refinement", name)

  private def totalMatches(order: Fields, addIssue: AddIssue): Unit =
    val prices = order("items") match
      case Items(items) => items.collect { case Fields(item) => asNumber(item("qty")) * asNumber(item("price")) }
      case _ => js.Array[Double]()
    if math.abs(prices.foldLeft(0.0)(_ + _) - asNumber(order("total"))) > 0.005 then
      addIssue("total", "Total does not match the items")
