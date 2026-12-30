package buffer

/** A row that is tracked while the list around it changes. */
class Marker(var line: Int, val link: Link)

/** An OSC 8 link and the rows it is on. [key] is `id;;uri`, for links that name an id. */
class Link(val id: Int, val key: String?, val uri: String) {
    val lines = mutableListOf<Marker>()
}

/** The markers of one buffer. */
class Markers(private val links: LinkService) : ListObserver {
    private val markers = mutableListOf<Marker>()

    val size get() = markers.size

    fun add(line: Int, link: Link) = Marker(line, link).also { markers += it }

    fun clearLine(line: Int) = disposeIf { it.line == line }

    fun clear() = disposeIf { true }

    override fun onTrim(amount: Int) = disposeIf {
        it.line -= amount
        it.line < 0
    }

    override fun onInsert(index: Int, amount: Int) {
        for (marker in markers) {
            if (marker.line >= index) marker.line += amount
        }
    }

    override fun onDelete(index: Int, amount: Int) = disposeIf {
        val isDeleted = it.line >= index && it.line < index + amount
        if (!isDeleted && it.line > index) it.line -= amount
        isDeleted
    }

    private inline fun disposeIf(crossinline test: (Marker) -> Boolean) {
        if (markers.isEmpty()) return
        markers.removeAll { marker ->
            test(marker).also { disposed ->
                if (disposed) {
                    marker.line = -1
                    links.removeMarker(marker)
                }
            }
        }
    }
}

class LinkService {
    private val byKey = HashMap<String, Link>()
    private val byId = LinkedHashMap<Int, Link>()
    private var nextId = 1

    val links: Collection<Link> get() = byId.values

    /** Registers a link on a row and returns its id; a link with a known id and URI is reused. */
    fun register(markers: Markers, id: String?, uri: String, row: Int): Int {
        val key = id?.let { "$it;;$uri" }
        val known = key?.let(byKey::get)
        if (known != null) {
            addLine(markers, known.id, row)
            return known.id
        }
        val link = Link(nextId++, key, uri)
        link.lines += markers.add(row, link)
        if (key != null) byKey[key] = link
        byId[link.id] = link
        return link.id
    }

    /** Marks a row as part of a link unless it already is. */
    fun addLine(markers: Markers, linkId: Int, row: Int) {
        val link = byId[linkId] ?: return
        if (link.lines.none { it.line == row }) link.lines += markers.add(row, link)
    }

    fun removeMarker(marker: Marker) {
        val link = marker.link
        if (!link.lines.remove(marker) || link.lines.isNotEmpty()) return
        if (link.key != null) byKey.remove(link.key)
        byId.remove(link.id)
    }
}
