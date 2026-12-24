@file:JsModule("react-dom/client")
@file:JsNonModule

internal external interface Root {
    fun render(element: dynamic)
    fun unmount()
}

internal external fun createRoot(container: Node): Root
