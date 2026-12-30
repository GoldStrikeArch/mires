// Names a `\p{..}` escape accepts, by edition.

package acorn

private class PropertyNames(private val names: Set<String>, private val ecmaVersions: Map<Int, Set<String>>) {
    /** Whether an edition up to `ecmaVersion` added the name. */
    fun contains(name: String, ecmaVersion: Int): Boolean =
        name in names || ecmaVersions.any { (version, added) -> version <= ecmaVersion && name in added }
}

private fun words(text: String): Set<String> = text.split(' ').toSet()

private val generalCategories = words(GENERAL_CATEGORIES)
private val binary = PropertyNames(generalCategories, BINARY_PROPERTIES.mapValues { words(it.value) })
private val ofStrings = words(PROPERTIES_OF_STRINGS)
private val scripts = PropertyNames(emptySet(), SCRIPTS.mapValues { words(it.value) })

fun isBinaryProperty(name: String, ecmaVersion: Int): Boolean = binary.contains(name, ecmaVersion)

fun isPropertyOfStrings(name: String, ecmaVersion: Int): Boolean = ecmaVersion >= 14 && name in ofStrings

/** Whether `value` belongs to the property `name`, or null if there is no such property. */
fun isPropertyValue(name: String, value: String, ecmaVersion: Int): Boolean? = when (name) {
    "General_Category", "gc" -> value in generalCategories
    "Script", "sc", "Script_Extensions", "scx" -> scripts.contains(value, ecmaVersion)
    else -> null
}
