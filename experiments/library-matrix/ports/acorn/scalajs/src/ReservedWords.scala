// Words that cannot name a variable although they are no keywords of the edition.

package acorn

final class ReservedWords(ecmaVersion: Int, inModule: Boolean):
  private val sloppy =
    val words =
      // acorn allows reserved words in ES3 unless it is told otherwise.
      if ecmaVersion < 5 then Set.empty[String]
      else if ecmaVersion == 5 then Set("class", "enum", "extends", "super", "const", "export", "import")
      else Set("enum")
    if inModule && ecmaVersion >= 5 then words + "await" else words

  private val strict =
    sloppy ++ Set("implements", "interface", "let", "package", "private", "protected", "public", "static", "yield")

  private val strictBind = strict ++ Set("eval", "arguments")

  def contains(name: String, inStrictMode: Boolean): Boolean = (if inStrictMode then strict else sloppy).contains(name)

  /** Whether strict mode forbids binding or assigning to the name. */
  def forbidsStrictBinding(name: String): Boolean = strictBind.contains(name)
