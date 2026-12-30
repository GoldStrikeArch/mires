package cmdk

import scala.scalajs.js
import scala.scalajs.js.Dynamic.literal
import scala.scalajs.js.JSConverters.*

/** The host elements of cmdk and of the application. React writes the attributes in this order. */
object Elements:
  /** @radix-ui/react-primitive: a component around each element, which copies its props. */
  private def primitive(tag: String): js.Function1[js.Object, Node] =
    props => React.element(tag, js.Object.assign(js.Object(), props))

  private val div = primitive("div")
  private val inputBox = primitive("input")

  private def handler(action: Option[() => Unit]): js.UndefOr[js.Function0[Unit]] =
    action.map(run => run: js.Function0[Unit]).orUndefined

  private val hiddenStyle = literal(
    position = "absolute",
    width = "1px",
    height = "1px",
    padding = "0",
    margin = "-1px",
    overflow = "hidden",
    clip = "rect(0, 0, 0, 0)",
    whiteSpace = "nowrap",
    borderWidth = "0"
  )

  def root(className: String, onKeyDown: js.Function1[dom.KeyEvent, Unit], label: String, ids: MenuIds)(
      content: Node
  ): Node =
    val labelProps =
      literal(`cmdk-label` = "", htmlFor = ids.input, id = ids.label, style = hiddenStyle, children = label)
    val children = js.Array(React.element("label", labelProps), content)
    React.elements(
      div,
      literal(tabIndex = -1, className = className, `cmdk-root` = "", onKeyDown = onKeyDown, children = children)
    )

  def item(
      ref: Ref[dom.Element | Null],
      id: String,
      disabled: Boolean,
      selected: Boolean,
      onPointerMove: Option[() => Unit],
      onClick: Option[() => Unit]
  )(content: Node): Node =
    React.element(
      div,
      literal(
        ref = ref,
        id = id,
        `cmdk-item` = "",
        role = "option",
        `aria-disabled` = disabled,
        `aria-selected` = selected,
        `data-disabled` = disabled,
        `data-selected` = selected,
        onPointerMove = handler(onPointerMove),
        onClick = handler(onClick),
        children = content
      )
    )

  def group(ref: Ref[dom.Element | Null], className: String, hidden: Boolean, heading: Option[Node])(
      items: Node
  ): Node =
    React.elements(
      div,
      literal(
        ref = ref,
        className = className,
        `cmdk-group` = "",
        role = "presentation",
        hidden = Option.when(hidden)(true).orUndefined,
        children = js.Array(heading.orUndefined, items)
      )
    )

  def groupHeading(ref: Ref[dom.Element | Null], id: String)(heading: Node): Node =
    React.element(
      "div",
      literal(ref = ref, `cmdk-group-heading` = "", `aria-hidden` = true, id = id, children = heading)
    )

  def groupItems(labelledBy: Option[String])(items: Node): Node =
    React.element(
      "div",
      literal(
        `cmdk-group-items` = "",
        role = "group",
        `aria-labelledby` = labelledBy.orUndefined,
        children = items
      )
    )

  def separator: Node = React.element(div, literal(`cmdk-separator` = "", role = "separator"))

  def input(autoFocus: Boolean, placeholder: String, ids: MenuIds, active: Option[String], value: String)(
      onChange: js.Function1[dom.ChangeEvent, Unit]
  ): Node =
    React.element(
      inputBox,
      literal(
        autoFocus = autoFocus,
        placeholder = placeholder,
        `cmdk-input` = "",
        autoComplete = "off",
        autoCorrect = "off",
        spellCheck = false,
        `aria-autocomplete` = "list",
        role = "combobox",
        `aria-expanded` = true,
        `aria-controls` = ids.list,
        `aria-labelledby` = ids.label,
        `aria-activedescendant` = active.orUndefined,
        id = ids.input,
        `type` = "text",
        value = value,
        onChange = onChange
      )
    )

  def list(ref: Ref[dom.Element | Null], maxHeight: String, active: Option[String], id: String)(
      content: Node
  ): Node =
    React.element(
      div,
      literal(
        ref = ref,
        style = literal(maxHeight = maxHeight, overflow = "auto"),
        `cmdk-list` = "",
        role = "listbox",
        tabIndex = -1,
        `aria-activedescendant` = active.orUndefined,
        `aria-label` = "Suggestions",
        id = id,
        children = content
      )
    )

  /** `onRef` is a new function in every render, as in the original, so that React sets it again. */
  def listSizer(onRef: js.Function1[dom.Element | Null, Unit])(content: Node): Node =
    React.element("div", literal(ref = onRef, `cmdk-list-sizer` = "", children = content))

  def empty(className: String)(content: Node): Node =
    React.element(div, literal(className = className, `cmdk-empty` = "", role = "presentation", children = content))

  /** An element of the application, which has nothing but a text. */
  def text(tag: String, content: String): Node = React.element(tag, literal(children = content))
