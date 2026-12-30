package prosemirror

/** An attribute value, and what documents and steps are serialized to. All numbers are integers. */
sealed interface Json {
    /** The name that `validate` specifications use for the type of the value. */
    val typeName: String
}

data object JsonNull : Json {
    override val typeName get() = "null"
}

data class JsonBoolean(val value: Boolean) : Json {
    override val typeName get() = "boolean"
}

data class JsonNumber(val value: Int) : Json {
    override val typeName get() = "number"
}

data class JsonString(val value: String) : Json {
    override val typeName get() = "string"
}

data class JsonArray(val items: List<Json>) : Json {
    override val typeName get() = "object"
}

data class JsonObject(val fields: Map<String, Json>) : Json {
    override val typeName get() = "object"

    operator fun get(name: String): Json? = fields[name]
}

fun jsonObjectOf(vararg fields: Pair<String, Json>) = JsonObject(linkedMapOf(*fields))

fun JsonObject.string(name: String): String? = (this[name] as? JsonString)?.value

fun JsonObject.int(name: String): Int? = (this[name] as? JsonNumber)?.value
