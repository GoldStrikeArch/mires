package zod

import kotlin.math.abs

/** The user-written functions of libraries/zod/functions.mjs. */
object Functions {
    fun unknown(kind: String, name: String): Nothing = throw IllegalArgumentException("unknown $kind $name")

    fun transform(name: String): (Any?, Payload) -> Any? = when (name) {
        "size" -> { value, _ -> if (value is String) value.length else itemsOf(value)?.size }
        "cents" -> { value, _ -> jsRound(value as Double * 100) }
        "upper" -> { value, _ -> (value as String).uppercase() }
        "split" -> { value, _ -> (value as String).split(",").toTypedArray() }
        "wrap" -> { value, _ -> Fields().also { it["value"] = value } }
        "fullName" -> { value, _ -> fieldsOf(value)?.let { "${textOf(it["first"])} ${textOf(it["last"])}" } }
        "toNumber" -> ::toNumber
        else -> unknown("transform", name)
    }

    private fun toNumber(value: Any?, payload: Payload): Any? {
        val number = numberOf(value)
        if (!number.isNaN()) return number
        payload.fail(Issue(Details.Custom, value, path = mutableListOf(), message = "Not a number"))
        return undefined
    }

    fun refinement(name: String): (Any?) -> Boolean = when (name) {
        "even" -> { value -> value as Double % 2 == 0.0 }
        "noSpaces" -> { value -> ' ' !in value as String }
        "passwordsMatch" -> { value -> fieldsOf(value)?.let { it["password"] === it["confirm"] } ?: false }
        "endAfterStart" -> { value -> fieldsOf(value)?.let { numberOf(it["end"]) >= numberOf(it["start"]) } ?: false }
        "notEmpty" -> { value -> value != null && Fields.keys(value.unsafeCast<Fields>()).isNotEmpty() }
        else -> unknown("refinement", name)
    }

    fun superRefinement(name: String): (Any?, AddIssue) -> Unit = when (name) {
        "uniqueItems" -> ::uniqueItems
        "totalMatches" -> ::totalMatches
        else -> unknown("super refinement", name)
    }

    private fun uniqueItems(value: Any?, addIssue: AddIssue) {
        val items = itemsOf(value) ?: return
        items.forEachIndexed { index, item ->
            if (items.indexOf(item) < index) addIssue(PathKey.Index(index.toDouble()), "Duplicate item at $index")
        }
    }

    private fun totalMatches(value: Any?, addIssue: AddIssue) {
        val order = fieldsOf(value) ?: return
        val sum = itemsOf(order["items"]).orEmpty().mapNotNull(::fieldsOf)
            .fold(0.0) { sum, item -> sum + numberOf(item["qty"]) * numberOf(item["price"]) }
        if (abs(sum - numberOf(order["total"])) > 0.005) {
            addIssue(PathKey.Name("total"), "Total does not match the items")
        }
    }
}
