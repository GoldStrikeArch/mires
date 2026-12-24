// `useVirtualizer` of @tanstack/react-virtual. Direct DOM updates are off, as by default.
package virtual

import scala.scalajs.js

private final class DirectUpdates(var enabled: Boolean)

private val countRenders: js.Function1[Int, Int] = _ + 1

private def applyDirectStyles(direct: Ref[DirectUpdates]): Unit =
  if direct.current.enabled then
    throw UnsupportedOperationException("direct DOM updates are outside this port")

def useVirtualizer(config: Config, useFlushSync: Boolean = true, directDomUpdates: Boolean = false): Virtualizer =
  val rerender = React.useRef(React.useReducer(countRenders, 0)._2).current
  val direct = React.useRef(DirectUpdates(directDomUpdates))
  direct.current.enabled = directDomUpdates
  val measuringFromRef = React.useRef(false)
  val onChange: OnChange = (instance, sync) =>
    applyDirectStyles(direct)
    if useFlushSync && sync && !measuringFromRef.current then ReactDOM.flushSync(rerender) else rerender()
    config.onChange.foreach(_(instance, sync))
  val resolved = config.copy(onChange = onChange)
  val instance = React.useState(() => Virtualizer(resolved))._1
  instance.setOptions(resolved)
  React.useLayoutEffect(() => instance.didMount(), js.Array())
  React.useLayoutEffect { () =>
    applyDirectStyles(direct)
    instance.willUpdate()
    js.undefined
  }
  React.useLayoutEffect { () =>
    applyDirectStyles(direct)
    js.undefined
  }
  instance
