package preact

/** options.js: the hooks through which `Hooks` and the driver extend the renderer. */
object Options:
  var vnode: Option[VNode => Unit] = None
  var root: Option[(Child, DomNode) => Unit] = None
  var diff: Option[VNode => Unit] = None
  var render: Option[VNode => Unit] = None
  var diffed: Option[VNode => Unit] = None
  var commit: Option[(VNode, Iterable[Component[?, ?]]) => Unit] = None
  var unmount: Option[VNode => Unit] = None
  var flushEffects: Option[() => Unit] = None
  var event: Option[Event => Event] = None
  var catchError: (Throwable, Option[VNode]) => Unit = preact.catchError
  var debounceRendering: (() => Unit) => Unit = _()
  var requestAnimationFrame: (() => Unit) => Unit = _()
