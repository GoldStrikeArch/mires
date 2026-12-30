// The untyped JavaScript values Zod reads and builds, and the host functions it calls on them.
// `undefined` is not a value of Kotlin's own, but `Any?` holds it, and `===` tells it from `null`.
// Kotlin's collections do not: see [Key].

package zod

external val undefined: Any?

/** Stand-ins in sets and maps for what Kotlin cannot hash: it takes `undefined` for `null`, and writes into an object. */
private enum class Key { UNDEFINED, OBJECT }

/** The key of a value in a set or a map of primitives. */
fun keyOf(value: Any?): Any? = when {
    value === undefined -> Key.UNDEFINED
    value === null || (typeOf(value) != "object" && typeOf(value) != "function") -> value
    else -> Key.OBJECT
}

fun valueOf(key: Any?): Any? = if (key === Key.UNDEFINED) undefined else key

/** An object of the input or the output, which is read by key. */
@JsName("Object")
external class Fields {
    companion object {
        fun keys(fields: Fields): Array<String>
        fun assign(target: Fields, source: Fields): Fields
        fun getPrototypeOf(fields: Fields): Any?
    }
}

external object Reflect {
    fun ownKeys(target: Fields): Array<String>
    fun has(target: Fields, key: String): Boolean
}

external object URL {
    fun canParse(text: String): Boolean
}

@JsName("RegExp")
external class NativeRegExp(source: String, flags: String = definedExternally) {
    var lastIndex: Int
    fun test(text: String): Boolean
}

external class WeakMap<K : Any, V : Any> {
    operator fun get(key: K): V?
    operator fun set(key: K, value: V)
}

external class WeakSet<T> {
    fun add(value: T)
    fun has(value: T): Boolean
}

@JsName("String")
external fun textOf(value: Any?): String

@JsName("Number")
external fun numberOf(value: Any?): Double

@JsName("Boolean")
external fun booleanOf(value: Any?): Boolean

private external interface ObjectMethod {
    fun call(target: Fields, key: String): Boolean
}

@JsName("Object.prototype.hasOwnProperty")
private external val hasOwnProperty: ObjectMethod

@JsName("Object.prototype.propertyIsEnumerable")
private external val propertyIsEnumerable: ObjectMethod

/** Array elements and fields can be `undefined`, so they are read and written without a type. */
operator fun Fields.get(key: String): Any? = asDynamic()[key]

operator fun Fields.set(key: String, value: Any?) {
    asDynamic()[key] = value
}

fun Fields.has(key: String): Boolean = Reflect.has(this, key)
fun Fields.hasOwn(key: String): Boolean = hasOwnProperty.call(this, key)
fun Fields.isEnumerable(key: String): Boolean = propertyIsEnumerable.call(this, key)

fun Array<Any?>.setLength(length: Int) {
    asDynamic().length = length
}

fun Array<Any?>.push(value: Any?) {
    asDynamic().push(value)
}

/** An array of this length without elements. */
@JsName("Array")
external fun arrayOfLength(length: Int): Array<Any?>

fun typeOf(value: Any?): String = jsTypeOf(value)

/** The value as an object that is neither `null` nor an array. */
fun fieldsOf(value: Any?): Fields? =
    if (typeOf(value) == "object" && value !== null && value !is Array<*>) value.unsafeCast<Fields>() else null

/** The value as an array. */
fun itemsOf(value: Any?): Array<Any?>? = if (value is Array<*>) value.unsafeCast<Array<Any?>>() else null

/** `length` of any value that has one, which need not be a number. */
fun lengthOf(value: Any?): Any? = if (value == null) undefined else value.asDynamic().length

/** Kotlin's own `trim` removes other characters. */
fun String.jsTrim(): String = asDynamic().trim().unsafeCast<String>()

fun String.replaceAll(pattern: NativeRegExp, replacement: String): String =
    asDynamic().replace(pattern, replacement).unsafeCast<String>()

private fun Fields.constructorFields(): Fields? =
    this["constructor"].let { if (typeOf(it) == "function") it.unsafeCast<Fields>() else null }

/** Zod's `isPlainObject`: not an instance of a class. */
fun Fields.isPlain(): Boolean {
    val constructor = constructorFields() ?: return true
    return fieldsOf(constructor["prototype"])?.hasOwn("isPrototypeOf") ?: false
}

/** The name of the class of an object that is not a plain one. */
fun Fields.className(): String? =
    if (Fields.getPrototypeOf(this) === Fields.getPrototypeOf(Fields())) null
    else constructorFields()?.let { textOf(it["name"]) }

/** Zod's `shallowClone`, for the values a default can have here. */
fun shallowClone(value: Any?): Any? {
    val fields = fieldsOf(value)
    if (fields != null && fields.isPlain()) return Fields.assign(Fields(), fields)
    return itemsOf(value)?.copyOf() ?: value
}
