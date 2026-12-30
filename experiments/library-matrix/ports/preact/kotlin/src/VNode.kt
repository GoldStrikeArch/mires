// create-element.js and the types of internal.d.ts.

internal sealed interface Key
internal data class Id(val id: Int) : Key
internal data class Name(val name: String) : Key

internal typealias Handler = (Event) -> Unit
internal typealias Cleanup = () -> Unit

/** The value of an attribute. Styles are compared by identity, as Preact compares objects. */
internal sealed interface Value {
    data class Text(val text: String) : Value
    data class Number(val number: Int) : Value
    data class Flag(val flag: Boolean) : Value
    class Style(val properties: Map<String, String?>) : Value
    data class Listener(val handler: Handler) : Value
}

internal class Attribute(val name: String, val value: Value?)

internal class RefObject<T>(var current: T)

internal sealed interface Ref
internal data class ObjectRef(val target: RefObject<DomNode?>) : Ref
internal data class CallbackRef(val attach: (DomNode?) -> Cleanup?) : Ref

/** What components render; `null` is a hole. */
internal sealed interface Child
internal class Text(val text: String) : Child
internal class Children(val items: List<Child?>) : Child

internal sealed interface Kind
internal class TextNode(val text: String) : Kind
internal class Element(val tag: String, val attributes: List<Attribute>, val children: Child?) : Kind
internal open class ComponentElement<P>(val type: ComponentType<P>, val props: P) : Kind
internal class FragmentElement(val children: Child?) : ComponentElement<Child?>(Fragment, children)

/** Copies of one vnode share its `original`, which is 0 after a failed diff. */
internal class VNode(val kind: Kind, val key: Key?, val ref: Ref?, var original: Int) : Child {
    var children: MutableList<VNode?>? = null
    var parent: VNode? = null
    var depth = 0
    var dom: DomNode? = null
    var component: Component<*, *>? = null

    /** The position among the siblings; while they are being matched, that of the old vnode. */
    var index = -1
    var needsInsertion = false
    var isMatched = false
    var isLisCandidate = false

    val isDom get() = kind !is ComponentElement<*>

    /** The next version of the vnode, for a component that renders on its own. */
    fun next() = VNode(kind, key, ref, original + 1).also {
        it.children = children
        it.parent = parent
        it.depth = depth
        it.dom = dom
        it.component = component
        it.index = index
        it.isMatched = isMatched
    }
}
