/**
 * The host elements of cmdk and of the application. React writes the attributes in the order in which
 * they are set here.
 */
internal external interface HiddenStyle {
    var position: String
    var width: String
    var height: String
    var padding: String
    var margin: String
    var overflow: String
    var clip: String
    var whiteSpace: String
    var borderWidth: String
}

internal external interface ScrollStyle {
    var maxHeight: String
    var overflow: String
}

internal external interface Html {
    var ref: Any?
    var id: String
    var className: String
    var htmlFor: String
    var style: Any
    var role: String
    var tabIndex: Int
    var hidden: Boolean?
    var type: String
    var value: String
    var placeholder: String
    var autoFocus: Boolean
    var autoComplete: String
    var autoCorrect: String
    var spellCheck: Boolean
    var onKeyDown: (KeyEvent) -> Unit
    var onChange: (ChangeEvent) -> Unit
    var onPointerMove: (() -> Unit)?
    var onClick: (() -> Unit)?
    var children: Any?
}

/** An attribute with a name that is no Kotlin identifier. */
private operator fun Html.set(name: String, value: Any?) {
    asDynamic()[name] = value
}

private inline fun element(tag: String, fill: Html.() -> Unit) = jsx(tag, props<Html>(fill))

/** @radix-ui/react-primitive: a component around each element, which copies its props. */
private fun primitive(tag: String) = { props: Html -> jsx(tag, JsObject.assign(props<Html> {}, props)) }

private val div = primitive("div")
private val inputBox = primitive("input")

private val hiddenStyle = props<HiddenStyle> {
    position = "absolute"
    width = "1px"
    height = "1px"
    padding = "0"
    margin = "-1px"
    overflow = "hidden"
    clip = "rect(0, 0, 0, 0)"
    whiteSpace = "nowrap"
    borderWidth = "0"
}

internal fun rootElement(
    className: String,
    onKeyDown: (KeyEvent) -> Unit,
    label: String,
    ids: MenuIds,
    content: Any?,
) = jsxs(div, props<Html> {
    tabIndex = -1
    this.className = className
    this["cmdk-root"] = ""
    this.onKeyDown = onKeyDown
    children = arrayOf(
        element("label") {
            this["cmdk-label"] = ""
            htmlFor = ids.input
            id = ids.label
            style = hiddenStyle
            children = label
        },
        content,
    )
})

internal fun itemElement(
    ref: Ref<Element?>,
    id: String,
    disabled: Boolean,
    selected: Boolean,
    onPointerMove: (() -> Unit)?,
    onClick: (() -> Unit)?,
    content: Any?,
) = jsx(div, props<Html> {
    this.ref = ref
    this.id = id
    this["cmdk-item"] = ""
    role = "option"
    this["aria-disabled"] = disabled
    this["aria-selected"] = selected
    this["data-disabled"] = disabled
    this["data-selected"] = selected
    this.onPointerMove = onPointerMove
    this.onClick = onClick
    children = content
})

internal fun groupElement(ref: Ref<Element?>, className: String, hidden: Boolean, heading: Any?, items: Any?) =
    jsxs(div, props<Html> {
        this.ref = ref
        this.className = className
        this["cmdk-group"] = ""
        role = "presentation"
        this.hidden = if (hidden) true else null
        children = arrayOf(heading, items)
    })

internal fun groupHeading(ref: Ref<Element?>, id: String, heading: Any) = element("div") {
    this.ref = ref
    this["cmdk-group-heading"] = ""
    this["aria-hidden"] = true
    this.id = id
    children = heading
}

internal fun groupItems(labelledBy: String?, items: Any?) = element("div") {
    this["cmdk-group-items"] = ""
    role = "group"
    this["aria-labelledby"] = labelledBy
    children = items
}

internal fun separatorElement() = jsx(div, props<Html> {
    this["cmdk-separator"] = ""
    role = "separator"
})

internal fun inputElement(
    autoFocus: Boolean,
    placeholder: String,
    ids: MenuIds,
    active: String?,
    value: String,
    onChange: (ChangeEvent) -> Unit,
) = jsx(inputBox, props<Html> {
    this.autoFocus = autoFocus
    this.placeholder = placeholder
    this["cmdk-input"] = ""
    autoComplete = "off"
    autoCorrect = "off"
    spellCheck = false
    this["aria-autocomplete"] = "list"
    role = "combobox"
    this["aria-expanded"] = true
    this["aria-controls"] = ids.list
    this["aria-labelledby"] = ids.label
    this["aria-activedescendant"] = active
    id = ids.input
    type = "text"
    this.value = value
    this.onChange = onChange
})

internal fun listElement(ref: Ref<Element?>, height: String, active: String?, id: String, content: Any?) =
    jsx(div, props<Html> {
        this.ref = ref
        style = props<ScrollStyle> {
            maxHeight = height
            overflow = "auto"
        }
        this["cmdk-list"] = ""
        role = "listbox"
        tabIndex = -1
        this["aria-activedescendant"] = active
        this["aria-label"] = "Suggestions"
        this.id = id
        children = content
    })

/** [onRef] is a new function in every render, as in the original, so that React sets it again. */
internal fun listSizer(onRef: (Element?) -> Unit, content: Any?) = element("div") {
    ref = onRef
    this["cmdk-list-sizer"] = ""
    children = content
}

internal fun emptyElement(className: String, content: Any?) = jsx(div, props<Html> {
    this.className = className
    this["cmdk-empty"] = ""
    role = "presentation"
    children = content
})

/** An element of the application, which has nothing but a text. */
internal fun textElement(tag: String, text: String) = element(tag) { children = text }

internal fun fragment(vararg content: Any?) = jsxs(Fragment, props<Html> { children = content })
