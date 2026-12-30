package prosemirror

data class DiffEnd(val a: Int, val b: Int)

fun findDiffStart(a: Fragment, b: Fragment, start: Int): Int? {
    var pos = start
    var i = 0
    while (true) {
        if (i == a.childCount || i == b.childCount) return if (a.childCount == b.childCount) null else pos
        val childA = a.child(i)
        val childB = b.child(i)
        i++
        if (childA === childB) {
            pos += childA.nodeSize
            continue
        }
        if (!childA.sameMarkup(childB)) return pos
        if (childA is TextNode && childB is TextNode && childA.text != childB.text) {
            val textA = childA.text
            val textB = childB.text
            var j = 0
            while (j < textA.length && j < textB.length && textA[j] == textB[j]) j++
            if (j > 0 && j < textA.length && j < textB.length &&
                textA[j - 1].isHighSurrogate() && textA[j].isLowSurrogate()
            ) {
                j--
            }
            return pos + j
        }
        if (childA.content.size > 0 || childB.content.size > 0) {
            findDiffStart(childA.content, childB.content, pos + 1)?.let { return it }
        }
        pos += childA.nodeSize
    }
}

fun findDiffEnd(a: Fragment, b: Fragment, endA: Int, endB: Int): DiffEnd? {
    var posA = endA
    var posB = endB
    var indexA = a.childCount
    var indexB = b.childCount
    while (true) {
        if (indexA == 0 || indexB == 0) return if (indexA == indexB) null else DiffEnd(posA, posB)
        val childA = a.child(--indexA)
        val childB = b.child(--indexB)
        val size = childA.nodeSize
        if (childA === childB) {
            posA -= size
            posB -= size
            continue
        }
        if (!childA.sameMarkup(childB)) return DiffEnd(posA, posB)
        if (childA is TextNode && childB is TextNode && childA.text != childB.text) {
            val textA = childA.text
            val textB = childB.text
            var iA = textA.length
            var iB = textB.length
            while (iA > 0 && iB > 0 && textA[iA - 1] == textB[iB - 1]) {
                iA--
                iB--
            }
            if (iA > 0 && iB > 0 && iA < textA.length &&
                textA[iA - 1].isHighSurrogate() && textA[iA].isLowSurrogate()
            ) {
                iA++
                iB++
            }
            return DiffEnd(posA - (textA.length - iA), posB - (textB.length - iB))
        }
        if (childA.content.size > 0 || childB.content.size > 0) {
            findDiffEnd(childA.content, childB.content, posA - 1, posB - 1)?.let { return it }
        }
        posA -= size
        posB -= size
    }
}
