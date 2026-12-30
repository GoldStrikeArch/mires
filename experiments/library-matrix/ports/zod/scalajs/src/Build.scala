// Builds the described schema with the combinators, as libraries/zod/program.mjs does.

package zod

import scala.collection.mutable
import scala.scalajs.js
import scala.scalajs.js.annotation.JSName

@js.native
trait CheckDescription extends js.Object:
  val check: String = js.native
  val value: js.UndefOr[js.Any] = js.native
  val message: js.UndefOr[String] = js.native
  val abort: js.UndefOr[Boolean] = js.native
  val path: js.UndefOr[js.Array[PathKey]] = js.native
  val pattern: js.UndefOr[String] = js.native
  val flags: js.UndefOr[String] = js.native
  val name: js.UndefOr[String] = js.native

@js.native
trait Description extends js.Object:
  @JSName("type") val kind: String = js.native
  val message: js.UndefOr[String] = js.native
  val abort: js.UndefOr[Boolean] = js.native
  val checks: js.UndefOr[js.Array[CheckDescription]] = js.native
  val coerce: js.UndefOr[Boolean] = js.native
  val values: js.UndefOr[js.Array[js.Any]] = js.native
  val element: js.UndefOr[Description] = js.native
  val items: js.UndefOr[js.Array[Description]] = js.native
  val rest: js.UndefOr[Description] = js.native
  val shape: js.UndefOr[js.Dictionary[Description]] = js.native
  val mode: js.UndefOr[String] = js.native
  val catchall: js.UndefOr[Description] = js.native
  val key: js.UndefOr[Description] = js.native
  val options: js.UndefOr[js.Array[Description]] = js.native
  val discriminator: js.UndefOr[String] = js.native
  val left: js.UndefOr[Description] = js.native
  val right: js.UndefOr[Description] = js.native
  val inner: js.UndefOr[Description] = js.native

  /** A description for a record, any value for a default or a catch. */
  val value: js.Any = js.native
  val name: js.UndefOr[String] = js.native
  @JSName("in") val from: js.UndefOr[Description] = js.native
  @JSName("out") val to: js.UndefOr[Description] = js.native

final class Builder(descriptions: js.Dictionary[Description]):
  private val definitions = mutable.HashMap.empty[String, Schema]
  for (name, d) <- descriptions do definitions(name) = build(d)

  def build(d: Description): Schema =
    val params = Params(d.message.toOption, d.abort.getOrElse(false))
    val checks = d.checks.fold(IndexedSeq.empty)(_.map(buildCheck).toIndexedSeq)
    val coerce = d.coerce.getOrElse(false)
    d.kind match
      case "string" => StringSchema(coerce, params, checks)
      case "number" => NumberSchema(coerce, params, checks)
      case "boolean" => BooleanSchema(coerce, params, checks)
      case "int" => Formats.int(params, checks)
      case "email" => Formats.email(params, checks)
      case "url" => Formats.url(params, checks)
      case "uuid" => Formats.uuid(params, checks)
      case "null" => NothingSchema(null, "null", params, checks)
      case "undefined" => NothingSchema(undefined, "undefined", params, checks)
      case "any" | "unknown" => AnySchema(checks)
      case "never" => NeverSchema(params, checks)
      case "literal" => LiteralSchema(d.values.get.toIndexedSeq, params, checks)
      case "enum" => LiteralSchema.enumeration(d.values.get.map(asText), params, checks)
      case "array" => ArraySchema(build(d.element.get), params, checks)
      case "tuple" => TupleSchema(buildAll(d.items.get), d.rest.toOption.map(build), params, checks)
      case "object" =>
        val shape = mutable.LinkedHashMap.from(d.shape.get.view.mapValues(build))
        ObjectSchema(shape, buildCatchall(d), params, checks)
      case "record" => RecordSchema(build(d.key.get), build(d.value.asInstanceOf[Description]), params, checks)
      case "union" => UnionSchema(buildAll(d.options.get), params, checks)
      case "discriminatedUnion" => DiscriminatedUnion(d.discriminator.get, buildAll(d.options.get), params, checks)
      case "intersection" => IntersectionSchema(build(d.left.get), build(d.right.get), checks)
      case "optional" => OptionalSchema(build(d.inner.get), checks)
      case "nullable" => NullableSchema(build(d.inner.get), checks)
      case "default" => DefaultSchema(build(d.inner.get), d.value, checks)
      case "catch" => CatchSchema(build(d.inner.get), _ => d.value, checks)
      case "transform" => TransformSchema(Functions.transform(d.name.get), checks)
      case "pipe" => PipeSchema(build(d.from.get), build(d.to.get), checks)
      case "ref" => LazySchema(() => definitions(d.name.get), checks)
      case kind => Functions.unknown("schema type", kind)

  private def buildAll(descriptions: js.Array[Description]): IndexedSeq[Schema] =
    descriptions.map(build).toIndexedSeq

  private def buildCatchall(d: Description): Option[Schema] =
    d.catchall.toOption.map(build).orElse:
      d.mode.toOption.collect:
        case "strict" => NeverSchema()
        case "loose" => AnySchema()

  private def buildCheck(d: CheckDescription): Check =
    val params = Params(d.message.toOption, d.abort.getOrElse(false))
    def number = d.value.asInstanceOf[Double]
    def text = d.value.asInstanceOf[String]
    d.check match
      case "minLength" => MinLength(number, params)
      case "maxLength" => MaxLength(number, params)
      case "length" => ExactLength(number, params)
      case "regex" => RegexFormat(js.RegExp(d.pattern.get, d.flags.getOrElse("")), params)
      case "startsWith" => StartsWith(text, params)
      case "endsWith" => EndsWith(text, params)
      case "includes" => Includes(text, params)
      case "trim" => Overwrite(_.jsTrim)
      case "toLowerCase" => Overwrite(_.toLowerCase)
      case "gt" => GreaterThan(number, false, params)
      case "gte" => GreaterThan(number, true, params)
      case "lt" => LessThan(number, false, params)
      case "lte" => LessThan(number, true, params)
      case "multipleOf" => MultipleOf(number, params)
      case "refine" => Refine(Functions.refinement(d.name.get), d.path.fold(Seq.empty)(_.toSeq), params)
      case "superRefine" => SuperRefine(Functions.superRefinement(d.name.get))
      case check => Functions.unknown("check", check)
