/** A plain JS object filled in place, the usual way to write props. */
internal inline fun <T : Any> props(fill: T.() -> Unit): T = js("({})").unsafeCast<T>().apply(fill)
