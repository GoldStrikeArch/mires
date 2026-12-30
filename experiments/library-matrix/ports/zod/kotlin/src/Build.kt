// Builds the described schema with the combinators, as libraries/zod/program.mjs does.

package zod

external interface CheckDescription {
    val check: String
    val value: Any?
    val message: String?
    val abort: Boolean?
    val path: Array<Any>?
    val pattern: String?
    val flags: String?
    val name: String?
}

external interface Description {
    val type: String
    val message: String?
    val abort: Boolean?
    val checks: Array<CheckDescription>?
    val coerce: Boolean?
    val values: Array<Any?>?
    val element: Description?
    val items: Array<Description>?
    val rest: Description?
    val shape: Fields?
    val mode: String?
    val catchall: Description?
    val key: Description?
    val options: Array<Description>?
    val discriminator: String?
    val left: Description?
    val right: Description?
    val inner: Description?

    /** A description for a record, any value for a default or a catch. */
    val value: Any?
    val name: String?

    @JsName("in")
    val from: Description?

    @JsName("out")
    val to: Description?
}

class Builder(descriptions: Fields?) {
    private val definitions = descriptions?.let(::buildFields) ?: LinkedHashMap()

    fun build(description: Description?): Schema {
        val d = requireNotNull(description) { "a description is missing" }
        val params = Params(d.message, d.abort ?: false)
        val checks = d.checks.orEmpty().map(::buildCheck)
        val coerce = d.coerce ?: false
        return when (d.type) {
            "string" -> StringSchema(coerce, params, checks)
            "number" -> NumberSchema(coerce, params, checks)
            "boolean" -> BooleanSchema(coerce, params, checks)
            "int" -> Formats.int(params, checks)
            "email" -> Formats.email(params, checks)
            "url" -> Formats.url(params, checks)
            "uuid" -> Formats.uuid(params, checks)
            "null" -> NothingSchema(null, "null", params, checks)
            "undefined" -> NothingSchema(undefined, "undefined", params, checks)
            "any", "unknown" -> AnySchema(checks)
            "never" -> NeverSchema(params, checks)
            "literal" -> LiteralSchema(d.values.orEmpty().toList(), params, checks)
            "enum" -> LiteralSchema.enumeration(d.values.orEmpty().map(::textOf), params, checks)
            "array" -> ArraySchema(build(d.element), params, checks)
            "tuple" -> TupleSchema(buildAll(d.items), d.rest?.let(::build), params, checks)
            "object" -> ObjectSchema(buildFields(d.shape ?: Fields()), buildCatchall(d), params, checks)
            "record" -> RecordSchema(build(d.key), build(d.value.unsafeCast<Description>()), params, checks)
            "union" -> UnionSchema(buildAll(d.options), params, checks)
            "discriminatedUnion" ->
                DiscriminatedUnion(requireNotNull(d.discriminator), buildAll(d.options), params, checks)
            "intersection" -> IntersectionSchema(build(d.left), build(d.right), checks)
            "optional" -> OptionalSchema(build(d.inner), checks)
            "nullable" -> NullableSchema(build(d.inner), checks)
            "default" -> DefaultSchema(build(d.inner), d.value, checks)
            "catch" -> d.value.let { caught -> CatchSchema(build(d.inner), { caught }, checks) }
            "transform" -> TransformSchema(Functions.transform(d.name.orEmpty()), checks)
            "pipe" -> PipeSchema(build(d.from), build(d.to), checks)
            "ref" -> LazySchema({ definitions.getValue(d.name.orEmpty()) }, checks)
            else -> Functions.unknown("schema type", d.type)
        }
    }

    private fun buildAll(descriptions: Array<Description>?): List<Schema> = descriptions.orEmpty().map(::build)

    private fun buildFields(descriptions: Fields): LinkedHashMap<String, Schema> =
        Fields.keys(descriptions).associateWithTo(LinkedHashMap()) { build(descriptions[it].unsafeCast<Description>()) }

    private fun buildCatchall(d: Description): Schema? = d.catchall?.let(::build) ?: when (d.mode) {
        "strict" -> NeverSchema()
        "loose" -> AnySchema()
        else -> null
    }

    private fun buildCheck(d: CheckDescription): Check {
        val params = Params(d.message, d.abort ?: false)
        fun number() = d.value as Double
        fun text() = d.value as String
        return when (d.check) {
            "minLength" -> MinLength(number(), params)
            "maxLength" -> MaxLength(number(), params)
            "length" -> ExactLength(number(), params)
            "regex" -> RegexFormat(NativeRegExp(d.pattern.orEmpty(), d.flags.orEmpty()), params)
            "startsWith" -> StartsWith(text(), params)
            "endsWith" -> EndsWith(text(), params)
            "includes" -> Includes(text(), params)
            "trim" -> Overwrite { it.jsTrim() }
            "toLowerCase" -> Overwrite { it.lowercase() }
            "gt" -> GreaterThan(number(), false, params)
            "gte" -> GreaterThan(number(), true, params)
            "lt" -> LessThan(number(), false, params)
            "lte" -> LessThan(number(), true, params)
            "multipleOf" -> MultipleOf(number(), params)
            "refine" -> Refine(Functions.refinement(d.name.orEmpty()), d.path.orEmpty().map(::pathKey), params)
            "superRefine" -> SuperRefine(Functions.superRefinement(d.name.orEmpty()))
            else -> Functions.unknown("check", d.check)
        }
    }

    private fun pathKey(key: Any): PathKey = if (key is Double) PathKey.Index(key) else PathKey.Name(textOf(key))
}
