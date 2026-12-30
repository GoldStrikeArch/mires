// Names a `\p{..}` escape accepts, by edition.

package acorn

object UnicodeProperties:
  private def words(text: String): Set[String] = text.split(' ').toSet

  private def editions(added: Seq[(Int, String)]): Seq[(Int, Set[String])] =
    added.map((ecmaVersion, names) => (ecmaVersion, words(names)))

  private val generalCategories = words(GeneralCategories)
  private val binary = editions(BinaryProperties)
  private val ofStrings = words(PropertiesOfStrings)
  private val scripts = editions(Scripts)

  /** Whether an edition up to `ecmaVersion` added the name. */
  private def contains(added: Seq[(Int, Set[String])], name: String, ecmaVersion: Int): Boolean =
    added.exists((version, names) => version <= ecmaVersion && names.contains(name))

  def isBinary(name: String, ecmaVersion: Int): Boolean = contains(binary, name, ecmaVersion) || generalCategories.contains(name)

  def isOfStrings(name: String, ecmaVersion: Int): Boolean = ecmaVersion >= 14 && ofStrings.contains(name)

  /** Whether `value` belongs to the property `name`, or nothing if there is no such property. */
  def isValue(name: String, value: String, ecmaVersion: Int): Option[Boolean] = name match
    case "General_Category" | "gc" => Some(generalCategories.contains(value))
    case "Script" | "sc" | "Script_Extensions" | "scx" => Some(contains(scripts, value, ecmaVersion))
    case _ => None
