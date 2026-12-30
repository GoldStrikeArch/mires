// The table of js-framework-benchmark, its toolbar and its statistics.
package preact

import scala.language.implicitConversions

final class ButtonProps(val id: String, val press: () => Unit)

val Button = component[ButtonProps]: props =>
  h("button", "type" := "button", "className" := "btn", "id" := props.id, on("onClick")(_ => props.press()))(props.id)

final class ToolbarProps(val size: Int, val dispatch: Action => Unit, val toggleTheme: () => Unit)

val Toolbar = component[ToolbarProps]: props =>
  val buttons = Command.values.toSeq.map: command =>
    val press = () => props.dispatch(Action.Run(command, props.size))
    Button(ButtonProps(command.id, press), Some(Key.Name(command.id)))
  h("div", "className" := "toolbar")(buttons, Button(ButtonProps("theme", props.toggleTheme)))

final class RowProps(val item: Row, val isSelected: Boolean, val dispatch: Action => Unit)

final class RowComponent(initialProps: RowProps)
    extends Component[RowProps, Unit](initialProps, ()), ShouldUpdate[RowProps, Unit]:
  def shouldComponentUpdate(nextProps: RowProps, nextState: Unit): Boolean =
    (nextProps.item ne props.item) || nextProps.isSelected != props.isSelected

  def render(): Child =
    val item = props.item
    val dispatch = props.dispatch
    h("tr", "className" := (if props.isSelected then "danger" else ""))(
      h("td", "className" := "col-md-1")(item.id.toString),
      h("td", "className" := "col-md-4")(
        h("a", on("onClick")(_ => dispatch(Action.Select(item.id))))(item.label)),
      h("td", "className" := "col-md-1")(
        h("a", on("onClick")(_ => dispatch(Action.Remove(item.id))))(
          h("span", "className" := "glyphicon glyphicon-remove", "aria-hidden" := "true")())),
      h("td", "className" := "col-md-6")())

val TableRow = ComponentType(RowComponent(_))

final class StatsProps(val count: Int, val selected: Int)

/** A list with keys, text, holes and an unkeyed nested list whose element types change. */
val Stats = component[StatsProps]: props =>
  import props.{count, selected}
  val title = Option.when(selected % 2 == 0)("even")
  val digits = (count + selected).toString.map: digit =>
    h(if digit.asDigit % 2 == 0 then "u" else "s")(digit.toString)
  Child.Many(Seq(
    h("b", Key.Name("count"))(count.toString),
    " rows",
    if selected != 0 then h("i", Key.Name("selected"), "title" := title)("row ", selected.toString) else Child.Hole,
    Child.Hole,
    digits))
