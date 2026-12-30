package cmdk

import scala.scalajs.js.JSConverters.*

/** The hooks of cmdk around a [[Menu]]. */
object Hooks:
  val menuContext: Context[Menu] = React.createContext()

  /** Keeps the value of the latest committed render. */
  def useAsRef[A](value: A): Ref[A] =
    val latest = React.useRef(value)
    React.useLayoutEffectAlways(latest.current = value)
    latest

  /** @radix-ui/react-id */
  def useRadixId(): String = s"radix-${React.useId()}"

  def useMenu(): Menu =
    React.useContext(menuContext).getOrElse(throw IllegalStateException("a part of a command menu needs a root"))

  /** Runs `select` against the state of the menu. React compares the results, so they are plain values:
    * a value that can be absent has [[useOptionalState]].
    */
  def useCommandState[A](select: MenuState => A): A =
    val menu = useMenu()
    React.useSyncExternalStore(menu.subscribe, () => select(menu.state))

  def useOptionalState[A](select: MenuState => Option[A]): Option[A] =
    useCommandState(state => select(state).orUndefined).toOption

  /** Tells the menu the value of an item or a group: `text`, else the rendered text of `source`. */
  def useValue(
      id: String,
      element: Ref[dom.Element | Null],
      text: Option[String],
      source: Ref[dom.Element | Null],
      keywords: Seq[String] = Nil
  ): Ref[Option[String]] =
    val current = React.useRef(Option.empty[String])
    val menu = useMenu()
    React.useLayoutEffectAlways:
      def rendered = Option(source.current).map(_.nn.textContent.trim)
      val value = text.map(_.trim).orElse(rendered).orElse(current.current)
      menu.setText(id, value, keywords.map(_.trim))
      // A group without a heading has no value, which upstream writes as "undefined".
      for element <- Option(element.current) do
        element.nn.setAttribute(Menu.ValueAttribute, value.getOrElse("undefined"))
      current.current = value
    current
