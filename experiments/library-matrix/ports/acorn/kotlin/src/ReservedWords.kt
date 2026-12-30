// Words that cannot name a variable although they are no keywords of the edition.

package acorn

private const val STRICT = "implements interface let package private protected public static yield"

class ReservedWords(ecmaVersion: Int, inModule: Boolean) {
    private val sloppy = when {
        // acorn allows reserved words in ES3 unless it is told otherwise.
        ecmaVersion < 5 -> emptySet()
        ecmaVersion == 5 -> words("class enum extends super const export import")
        else -> words("enum")
    } + if (inModule && ecmaVersion >= 5) setOf("await") else emptySet()

    private val strict = sloppy + words(STRICT)

    private val strictBind = strict + words("eval arguments")

    fun contains(name: String, inStrictMode: Boolean): Boolean = name in if (inStrictMode) strict else sloppy

    /** Whether strict mode forbids binding or assigning to the name. */
    fun forbidsStrictBinding(name: String): Boolean = name in strictBind

    private fun words(text: String): Set<String> = text.split(' ').toSet()
}
