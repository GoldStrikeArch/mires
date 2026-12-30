// The JavaScript built-ins the port uses.

package acorn

@JsName("Object")
external class JsObject

private external object Reflect {
    fun set(target: JsObject, key: String, value: Any?): Boolean
}

operator fun JsObject.set(key: String, value: Any?) {
    Reflect.set(this, key, value)
}

@JsName("RegExp")
private external class NativeRegExp(pattern: String, flags: String)

/** Whether the host accepts a literal that the validator accepted: it may know fewer flags and properties. */
fun isHostRegExp(pattern: String, flags: String): Boolean =
    try {
        NativeRegExp(pattern, flags)
        true
    } catch (_: Throwable) {
        false
    }

@JsName("BigInt")
private external fun nativeBigInt(literal: String): Any

/** The decimal digits of a BigInt literal without its suffix. */
fun bigIntDigits(literal: String): String = nativeBigInt(literal).toString()

external fun parseInt(text: String, radix: Int): Double
