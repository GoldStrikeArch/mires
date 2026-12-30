package zod

import scala.scalajs.js

/** Zod's English locale. */
object Messages:
  def english(issue: Issue): String = issue.details match
    case Details.InvalidType(expected, _, _) =>
      s"Invalid input: expected $expected, received ${received(issue.input)}"
    case Details.InvalidValue(Seq(only)) => s"Invalid input: expected ${quoted(only)}"
    case Details.InvalidValue(values) => s"Invalid option: expected one of ${values.map(quoted).mkString("|")}"
    case Details.TooBig(bound) => s"Too big: expected ${size(bound, "<")}"
    case Details.TooSmall(bound) => s"Too small: expected ${size(bound, ">")}"
    case Details.InvalidFormat(format) => invalidFormat(format)
    case Details.NotMultipleOf(divisor) => s"Invalid number: must be a multiple of $divisor"
    case Details.UnrecognizedKeys(keys) =>
      s"Unrecognized key${if keys.length > 1 then "s" else ""}: ${keys.map(quoted(_)).mkString(", ")}"
    case Details.InvalidKey(_) => "Invalid key in record"
    case Details.NoMatchingDiscriminator(_, options) if options.nonEmpty =>
      s"Invalid discriminator value. Expected ${options.map(option => s"'${asText(option)}'").mkString(" | ")}"
    case Details.NoMatchingDiscriminator(_, _) | Details.InvalidUnion(_) | Details.Custom => "Invalid input"

  private def invalidFormat(format: Format): String = format match
    case Format.Named(_, label, _) => s"Invalid $label"
    case Format.Regex(pattern) => s"Invalid string: must match pattern $pattern"
    case Format.Includes(part) => s"Invalid string: must include \"$part\""
    case Format.StartsWith(prefix) => s"Invalid string: must start with \"$prefix\""
    case Format.EndsWith(suffix) => s"Invalid string: must end with \"$suffix\""

  /** Zod's `stringifyPrimitive`. */
  private def quoted(value: js.Any): String = (value: Any) match
    case text: String => s"\"$text\""
    case _ => asText(value)

  /** Zod's `parsedType`, with the locale's names for the numbers that are not finite. */
  private def received(input: js.Any): String = (input: Any) match
    case number: Double if !number.isNaN && !number.isInfinite => "number"
    case number: Double => number.toString
    case null => "null"
    case Items(_) => "array"
    case Fields(fields) => fields.className.getOrElse("object")
    case _ => js.typeOf(input)

  private def size(bound: Bound, sign: String): String =
    val prefix = if bound.exact then "exactly " else if bound.inclusive then s"$sign=" else sign
    val amount = s"$prefix${bound.limit}"
    bound.origin match
      case "string" => s"string to have $amount characters"
      case "array" => s"array to have $amount items"
      case origin => s"$origin to be $amount"
