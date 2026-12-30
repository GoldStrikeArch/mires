// diff/props.js

/** Properties that Preact writes as attributes even when the element has them. */
private val attributeNames = setOf(
    "width", "height", "href", "list", "form", "tabIndex", "download", "rowSpan", "colSpan", "role", "popover",
)
private val captureSuffix = Regex("(PointerCapture)$|Capture$", RegexOption.IGNORE_CASE)
private val xlinkPrefix = Regex("xlink(H|:h)")
private val pluralName = Regex("sName$")

/**
 * A logical clock: an event that is still bubbling does not call a listener that an earlier one
 * attached above it.
 */
private var eventClock = 0
private val eventProxies = HashMap<String, (Event) -> Unit>()

internal fun setProperty(dom: DomNode, name: String, value: Value?, old: Value?, namespace: Namespace) {
    when {
        name == "style" -> setStyles(dom.style, value, old)
        name.startsWith("on") -> setListener(dom, name, (value as? Value.Listener)?.handler, old)
        namespace == Namespace.SVG ->
            setAttribute(dom, name.replaceFirst(xlinkPrefix, "h").replaceFirst(pluralName, "s"), value)
        name in attributeNames || !Reflect.has(dom, name) || !dom.assign(name, value.toJs() ?: "") ->
            setAttribute(dom, name, value)
    }
}

private fun Value?.toJs(): Any? =
    when (this) {
        is Value.Text -> text
        is Value.Number -> number
        is Value.Flag -> flag
        is Value.Listener -> handler
        is Value.Style, null -> null
    }

private fun setAttribute(dom: DomNode, name: String, value: Value?) {
    if (value is Value.Listener) return
    val attribute = value.toJs()
    when {
        attribute == null || attribute == false && name.getOrNull(4) != '-' -> dom.removeAttribute(name)
        name == "popover" && attribute == true -> dom.setAttribute(name, "")
        else -> dom.setAttribute(name, attribute)
    }
}

private fun setStyles(style: CssStyle, value: Value?, old: Value?) {
    if (value is Value.Text) {
        style.cssText = value.text
        return
    }
    if (old is Value.Text) style.cssText = ""
    val properties = (value as? Value.Style)?.properties.orEmpty()
    val oldProperties = (old as? Value.Style)?.properties.orEmpty()
    for (name in oldProperties.keys) {
        if (name !in properties) setStyle(style, name, null)
    }
    for ((name, property) in properties) {
        if (name !in oldProperties || property != oldProperties[name]) setStyle(style, name, property)
    }
}

private fun setStyle(style: CssStyle, name: String, value: String?) {
    if (name.startsWith('-')) style.setProperty(name, value ?: "") else Reflect.set(style, name, value ?: "")
}

private fun setListener(dom: DomNode, name: String, handler: Handler?, old: Value?) {
    val listeners = dom.stateOrDefault().listeners
    val listener = listeners.find { it.name == name } ?: Listener(name).also(listeners::add)
    listener.handler = handler
    if (handler != null && old is Value.Listener) return

    val proxy = eventProxies.getOrPut(name) { { event -> dispatch(name, event) } }
    listener.attached = eventClock
    val bubbling = name.replaceFirst(captureSuffix, "$1")
    val event = bubbling.drop(2).let { if (it[0] < 'a') it.lowercase() else it }
    if (handler != null) {
        dom.addEventListener(event, proxy, name != bubbling)
    } else {
        dom.removeEventListener(event, proxy, name != bubbling)
    }
}

private fun dispatch(name: String, event: Event) {
    val listener = event.currentTarget.state?.listeners?.find { it.name == name } ?: return
    val dispatched = event.dispatched
    if (dispatched == null) {
        event.dispatched = eventClock++
    } else if (dispatched < listener.attached) {
        return
    }
    listener.handler?.invoke(Options.event?.invoke(event) ?: event)
}
