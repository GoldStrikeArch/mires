/** Components whose props are one Kotlin object. */
internal external interface Boxed<P> {
    var value: P
}

internal external interface ProviderProps<T> {
    var value: T
    var children: Any?
}

/** A component with props of type [P]. A call makes an element of it. */
internal class Component<P>(render: (P) -> Any?) {
    private val type = { boxed: Boxed<P> -> render(boxed.value) }

    operator fun invoke(props: P) = jsx(type, box(props))

    operator fun invoke(props: P, key: String) = jsx(type, box(props), key)

    private fun box(props: P) = props<Boxed<P>> { value = props }
}

internal fun <T> provide(context: Context<T>, provided: T, content: Any?) =
    jsx(context.Provider, props<ProviderProps<T>> {
        value = provided
        children = content
    })
