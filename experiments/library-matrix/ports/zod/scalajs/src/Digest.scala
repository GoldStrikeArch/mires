package zod

import scala.scalajs.js

/** The hashes of the output. */
object Digest:
  def mix(hash: Int, word: Int): Int = (hash ^ word) * 16777619

  private def mixText(hash: Int, text: String): Int =
    val length = text.length
    val sized = mix(hash, length)
    if length == 0 then sized else mix(mix(mix(sized, text(0)), text(length >> 1)), text(length - 1))

  /** A finite double as two words: the integer part modulo 2^31, and the first ten fraction bits. */
  private def mixNumber(hash: Int, number: Double): Int =
    val low = number - math.floor(number / 2147483648.0) * 2147483648.0
    val whole = math.floor(low)
    mix(mix(hash, whole.toInt), ((low - whole) * 1024).toInt)

  def mixValue(hash: Int, value: js.Any): Int = (value: Any) match
    case () => mix(hash, 1)
    case null => mix(hash, 2)
    case flag: Boolean => mix(hash, if flag then 4 else 3)
    case number: Double => mixNumber(mix(hash, 5), number)
    case text: String => mixText(mix(hash, 6), text)
    case Items(items) => items.foldLeft(mix(mix(hash, 7), items.length))(mixValue)
    case Fields(fields) =>
      val keys = fields.fieldNames
      keys.foldLeft(mix(mix(hash, 8), keys.length))((hash, key) => mixValue(mixText(hash, key), fields(key)))
    case _ => mix(mix(hash, 8), 0)

  def mixIssues(hash: Int, issues: IndexedSeq[ZodIssue]): Int =
    issues.foldLeft(mix(hash, issues.length))(mixIssue)

  private def mixIssue(hash: Int, issue: ZodIssue): Int =
    val start = mix(mixText(hash, code(issue.details)), issue.path.length)
    val located = issue.path.foldLeft(start): (hash, key) =>
      key match
        case index: Double => mix(hash, index.toInt)
        case name: String => mixText(hash, name)
    val described = mixText(located, issue.message)
    issue.details match
      case Details.InvalidUnion(errors) => errors.foldLeft(described)(mixIssues)
      case Details.InvalidKey(issues) => mixIssues(described, issues)
      case _ => described

  def code(details: Details): String = details match
    case Details.InvalidType(_, _, _) => "invalid_type"
    case Details.InvalidValue(_) => "invalid_value"
    case Details.TooBig(_) => "too_big"
    case Details.TooSmall(_) => "too_small"
    case Details.InvalidFormat(_) => "invalid_format"
    case Details.NotMultipleOf(_) => "not_multiple_of"
    case Details.UnrecognizedKeys(_) => "unrecognized_keys"
    case Details.InvalidKey(_) => "invalid_key"
    case Details.InvalidUnion(_) | Details.NoMatchingDiscriminator(_, _) => "invalid_union"
    case Details.Custom => "custom"
