/** The parts of a command menu: input, list, items, groups, separator and the empty message. */
private class GroupContext(val id: String, val forceMount: Boolean)

private val groupContext = createContext<GroupContext>()

/** Whether every item and group shows, whatever its score is. */
private fun Menu.showsAll(state: MenuState, forceMount: Boolean) =
    forceMount || !options.shouldFilter || state.search.isEmpty()

internal class ItemProps(
    val value: String?,
    val keywords: List<String>,
    val disabled: Boolean,
    val onSelect: (String) -> Unit,
    val children: Any?,
)

internal val commandItem = Component<ItemProps> { props ->
    val disabled = props.disabled
    val id = useRadixId()
    val element = useElementRef()
    val group = useContext(groupContext)
    val menu = useMenu()
    val onSelect = useAsRef(props.onSelect)
    val forceMount = group?.forceMount ?: false

    useLayoutEffect({ if (forceMount) undefined else menu.addItem(id, group?.id) }, arrayOf(forceMount))
    val text = props.value ?: props.children as? String
    val current = useItemValue(id, element, text, source = element, keywords = props.keywords)

    // Null while nothing is selected, so that every item renders when the selection comes back.
    val selected = useCommandState { state ->
        if (state.value.isNullOrEmpty()) null else state.value == current.current
    }
    val render = useCommandState { state -> menu.showsAll(state, forceMount) || menu.isShown(id) }

    val select = { menu.setValue(current.current, scroll = false) }
    val choose = {
        select()
        onSelect.current(current.current.orEmpty())
    }
    useEffect({
        val target = element.current
        if (target == null || disabled) {
            undefined
        } else {
            target.addEventListener(SELECT_EVENT, choose);
            { target.removeEventListener(SELECT_EVENT, choose) }
        }
    }, arrayOf(render, props.onSelect, disabled))

    if (render) {
        itemElement(
            ref = element,
            id = id,
            disabled = disabled,
            selected = selected ?: false,
            onPointerMove = if (disabled || menu.options.disablePointerSelection) null else select,
            onClick = if (disabled) null else choose,
            content = props.children,
        )
    } else {
        null
    }
}

internal class GroupProps(
    val heading: Any?,
    val forceMount: Boolean,
    val className: String,
    val children: Array<ReactElement>,
)

internal val commandGroup = Component<GroupProps> { props ->
    val heading = props.heading
    val forceMount = props.forceMount
    val id = useRadixId()
    val element = useElementRef()
    val headingElement = useElementRef()
    val headingId = useRadixId()
    val menu = useMenu()
    val render = useCommandState { state -> menu.showsAll(state, forceMount) || id in state.groups }

    useLayoutEffect({ menu.addGroup(id) }, emptyArray<Any?>())
    useItemValue(id, element, text = heading as? String, source = headingElement)
    val context = useMemo({ GroupContext(id, forceMount) }, arrayOf(forceMount))

    groupElement(
        ref = element,
        className = props.className,
        hidden = !render,
        heading = heading?.let { groupHeading(headingElement, headingId, it) },
        items = groupItems(
            labelledBy = heading?.let { headingId },
            items = provide(groupContext, context, props.children),
        ),
    )
}

internal class SeparatorProps(val alwaysRender: Boolean)

internal val commandSeparator = Component<SeparatorProps> { props ->
    val render = useCommandState { it.search.isEmpty() }
    if (props.alwaysRender || render) separatorElement() else null
}

internal class InputProps(
    val value: String?,
    val onValueChange: (String) -> Unit,
    val placeholder: String,
    val autoFocus: Boolean,
)

internal val commandInput = Component<InputProps> { props ->
    val value = props.value
    val menu = useMenu()
    val search = useCommandState { it.search }
    val active = useCommandState { it.selectedItemId }

    useEffect({
        value?.let(menu::setSearch)
        undefined
    }, arrayOf(value))

    inputElement(props.autoFocus, props.placeholder, menu.ids, active, value ?: search) { event ->
        if (value == null) menu.setSearch(event.target.value)
        props.onValueChange(event.target.value)
    }
}

/** Publishes the height of [content] as a style property of [wrapper]. */
private fun observeHeight(content: Element, wrapper: Element): () -> Unit {
    var frame: Int? = null
    val observer = ResizeObserver {
        frame = requestAnimationFrame {
            wrapper.style.setProperty("--cmdk-list-height", "${content.offsetHeight.asDynamic().toFixed(1)}px")
        }
    }
    observer.observe(content)
    return {
        frame?.let(::cancelAnimationFrame)
        observer.unobserve(content)
    }
}

internal class ListProps(val maxHeight: String, val children: Array<ReactElement>)

internal val commandList = Component<ListProps> { props ->
    val wrapper = useElementRef()
    val height = useElementRef()
    val active = useCommandState { it.selectedItemId }
    val menu = useMenu()

    useEffect({
        val content = height.current
        val target = wrapper.current
        if (content != null && target != null) observeHeight(content, target) else undefined
    }, emptyArray<Any?>())

    val onRef = { element: Element? ->
        height.current = element
        menu.list = element
    }
    listElement(wrapper, props.maxHeight, active, menu.ids.list, listSizer(onRef, props.children))
}

internal class EmptyProps(val className: String, val children: Any?)

internal val commandEmpty = Component<EmptyProps> { props ->
    val render = useCommandState { it.count == 0 }
    if (render) emptyElement(props.className, props.children) else null
}
