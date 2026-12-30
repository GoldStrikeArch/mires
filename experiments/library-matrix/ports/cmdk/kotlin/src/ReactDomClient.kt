@file:JsModule("react-dom/client")
@file:JsNonModule

internal external interface Root {
    fun render(node: Any?)
    fun unmount()
}

internal external fun createRoot(container: Element): Root
