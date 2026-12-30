// diff/props.js
package preact

import scala.collection.mutable
import scala.scalajs.js

object Props:
  /** Properties that Preact writes as attributes even when the element has them. */
  private val attributeNames = Set(
    "width", "height", "href", "list", "form", "tabIndex", "download", "rowSpan", "colSpan", "role", "popover")
  private val captureSuffix = "(?i)(PointerCapture)$|Capture$".r
  private val xlinkPrefix = "xlink(H|:h)".r
  private val pluralName = "sName$".r

  /** A logical clock: an event that is still bubbling does not call a listener that an earlier one attached
    * above it.
    */
  private var eventClock = 0
  private val eventProxies = mutable.HashMap.empty[String, js.Function1[Event, Unit]]

  def set(dom: DomNode, name: String, value: Option[Value], old: Option[Value], namespace: Namespace): Unit =
    if name == "style" then setStyles(dom.style, value, old)
    else if name.startsWith("on") then setListener(dom, name, value, old)
    else if namespace == Namespace.Svg then
      setAttribute(dom, pluralName.replaceFirstIn(xlinkPrefix.replaceFirstIn(name, "h"), "s"), value)
    else if attributeNames(name) || !js.special.in(name, dom) || !dom.assign(name, toJs(value).getOrElse("")) then
      setAttribute(dom, name, value)

  private def toJs(value: Option[Value]): Option[js.Any] = value.collect:
    case Value.Text(text) => text
    case Value.Number(number) => number
    case Value.Flag(flag) => flag

  private def setAttribute(dom: DomNode, name: String, value: Option[Value]): Unit = value match
    case Some(Value.Listener(_)) =>
    case Some(Value.Flag(false)) if name.lift(4) != Some('-') => dom.removeAttribute(name)
    case Some(Value.Flag(true)) if name == "popover" => dom.setAttribute(name, "")
    case _ => toJs(value).fold(dom.removeAttribute(name))(dom.setAttribute(name, _))

  private def styles(value: Option[Value]) = value match
    case Some(Value.Styles(style)) => style.properties
    case _ => Style().properties

  private def setStyles(style: CssStyle, value: Option[Value], old: Option[Value]): Unit = value match
    case Some(Value.Text(css)) => style.cssText = css
    case _ =>
      if old.exists(_.isInstanceOf[Value.Text]) then style.cssText = ""
      val properties = styles(value)
      val oldProperties = styles(old)
      for name <- oldProperties.keysIterator if !properties.contains(name) do setStyle(style, name, None)
      for (name, property) <- properties if !oldProperties.get(name).contains(property) do
        setStyle(style, name, property)

  private def setStyle(style: CssStyle, name: String, value: Option[String]): Unit =
    if name.startsWith("-") then style.setProperty(name, value.getOrElse("")) else style(name) = value.getOrElse("")

  private def setListener(dom: DomNode, name: String, value: Option[Value], old: Option[Value]): Unit =
    val listeners = dom.stateOrNew.listeners
    val listener = listeners.find(_.name == name).getOrElse:
      val listener = Listener(name)
      listeners += listener
      listener
    listener.handler = value.collect { case Value.Listener(handler) => handler }
    if listener.handler.isEmpty || !old.exists(_.isInstanceOf[Value.Listener]) then
      val proxy = eventProxies.getOrElseUpdate(name, event => dispatch(name, event))
      listener.attached = eventClock
      val bubbling = captureSuffix.replaceFirstIn(name, "$1")
      val event = if bubbling(2) < 'a' then bubbling.drop(2).toLowerCase else bubbling.drop(2)
      if listener.handler.isDefined then dom.addEventListener(event, proxy, name != bubbling)
      else dom.removeEventListener(event, proxy, name != bubbling)

  private def dispatch(name: String, event: Event): Unit =
    for
      state <- event.currentTarget.state
      listener <- state.listeners.find(_.name == name)
    do
      val isStale = event.dispatched.exists(_ < listener.attached)
      if event.dispatched.isEmpty then
        event.dispatched = eventClock
        eventClock += 1
      if !isStale then listener.handler.foreach(_(Options.event.fold(event)(_(event))))
