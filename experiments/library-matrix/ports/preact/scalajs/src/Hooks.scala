// The state of preact/hooks, and its side of the renderer's options.
package preact

import scala.collection.mutable
import scala.collection.mutable.ArrayBuffer
import scala.scalajs.js
import scala.util.control.NonFatal

/** `Object.is`, for values that Preact compares by identity. */
def same(a: Any, b: Any): Boolean = js.Object.is(a.asInstanceOf[js.Any], b.asInstanceOf[js.Any])

sealed trait Hook

final class ReducerHook[S, A](component: Component[?, ?], var reduce: (S, A) => S, initialState: S) extends Hook:
  private var current = initialState
  private var next: Option[S] = None

  def value: S = current
  def isUpdated: Boolean = next.isDefined
  def isChanged: Boolean = next.exists(!same(current, _))

  val dispatch: A => Unit = action =>
    val state = next.getOrElse(current)
    val result = reduce(state, action)
    if !same(state, result) then
      next = Some(result)
      component.setState(identity)

  def applyNext(): Unit =
    next.foreach(current = _)
    next = None

final class EffectHook(val isPassive: Boolean) extends Hook, RenderCallback:
  private var run: () => Option[Cleanup] = () => None
  var cleanup: Option[Cleanup] = None
  var deps: Option[Seq[Any]] = None
  var pendingDeps: Option[Seq[Any]] = None

  /** The mounted component that gets the errors of a passive cleanup after the unmount. */
  var survivor: Option[Component[?, ?]] = None

  def update(deps: Seq[Any], run: () => Option[Cleanup]): Unit =
    this.run = run
    pendingDeps = Some(deps)

  def cleanUp(): Unit =
    val old = cleanup
    cleanup = None
    old.foreach(_())

  def invoke(): Unit = cleanup = run()

final class MemoHook[A] extends Hook:
  private var memo: Option[(Seq[Any], A)] = None

  def get(deps: Seq[Any], compute: => A): A = memo match
    case Some((`deps`, value)) => value
    case _ =>
      val value = compute
      memo = Some((deps, value))
      value

final class ContextHook extends Hook:
  var isSubscribed = false

final class Hooks:
  val list = ArrayBuffer.empty[Hook]
  var pendingEffects = ArrayBuffer.empty[EffectHook]
  var hasState = false

  /** Batched updates can restore the original value, and then need no render. */
  def allowsUpdate(hasNewProps: Boolean): Boolean =
    val updated = list.collect { case hook: ReducerHook[?, ?] if hook.isUpdated => hook }
    updated.isEmpty || hasNewProps || updated.exists(_.isChanged)

object CurrentHooks:
  private var index = 0
  private var current: Option[Component[?, ?]] = None
  private val afterPaintEffects = mutable.Queue.empty[Component[?, ?]]
  private var unmountCleanups = mutable.Queue.empty[EffectHook]

  def install(): Unit =
    Options.flushEffects = Some(() => flushUnmountCleanups(isPaint = false))
    Options.render = Some(beforeRender)
    Options.diffed = Some(afterDiff)
    Options.commit = Some((_, components) => components.foreach(runLayoutEffects))
    Options.unmount = Some(beforeUnmount)

  def component: Component[?, ?] = current.getOrElse(throw IllegalStateException("Hooks are called while rendering"))

  def hooks: Hooks = component.hooks.getOrElse:
    val hooks = Hooks()
    component.hooks = Some(hooks)
    hooks

  /** The next hook of the component; the first render creates it. */
  def next(create: => Hook): Hook =
    val list = hooks.list
    if index == list.size then list += create
    index += 1
    list(index - 1)

  private def runAll(effects: Iterable[EffectHook]): Unit =
    effects.foreach(_.cleanUp())
    effects.foreach(_.invoke())

  private def beforeRender(vnode: VNode): Unit =
    for
      component <- vnode.component
      hooks <- component.hooks
    do
      if current.contains(component) then component.renderCallbacks = ArrayBuffer.empty
      else runAll(hooks.pendingEffects)
      hooks.pendingEffects = ArrayBuffer.empty
      hooks.list.foreach:
        case hook: ReducerHook[?, ?] => hook.applyNext()
        case hook: EffectHook => hook.pendingDeps = None
        case _ =>
    // Set last: an effect flushed above can render another root.
    current = vnode.component
    index = 0

  private def afterDiff(vnode: VNode): Unit =
    for
      component <- vnode.component
      hooks <- component.hooks
    do
      if hooks.pendingEffects.nonEmpty then
        afterPaintEffects += component
        afterPaint(afterPaintEffects.size)
      hooks.list.foreach:
        case hook: EffectHook => hook.deps = hook.pendingDeps.orElse(hook.deps)
        case _ =>
    current = None

  private def runLayoutEffects(component: Component[?, ?]): Unit =
    val callbacks = component.renderCallbacks.toSeq
    try
      runAll(callbacks.collect { case effect: EffectHook => effect })
      component.renderCallbacks = callbacks.collect { case call: Call => call }.to(ArrayBuffer)
    catch case NonFatal(error) =>
      // Only this component skips its other effects; the commit rethrows to its boundary.
      component.renderCallbacks = ArrayBuffer(Call(() => throw error))

  private def beforeUnmount(vnode: VNode): Unit =
    for
      component <- vnode.component
      hooks <- component.hooks
    do
      var failure: Option[Throwable] = None
      hooks.list.foreach:
        case hook: EffectHook if hook.isPassive && hook.cleanup.isDefined =>
          hook.survivor = Iterator.iterate(vnode.parent)(_.flatMap(_.parent)).takeWhile(_.isDefined)
            .flatMap(_.flatMap(_.component)).find(_.parentDom.isDefined)
          unmountCleanups += hook
          afterPaint(unmountCleanups.size)
        case hook: EffectHook =>
          try hook.cleanUp()
          catch case NonFatal(error) => failure = Some(error)
        case _ =>
      component.hooks = None
      failure.foreach(Options.catchError(_, component.vnode.flatMap(_.parent)))

  /** The paint flush reports errors to the surviving component above. The render queue keeps them for
    * that flush.
    */
  private def flushUnmountCleanups(isPaint: Boolean): Unit =
    val deferred = mutable.Queue.empty[EffectHook]
    while unmountCleanups.nonEmpty do
      val hook = unmountCleanups.dequeue()
      try hook.cleanUp()
      catch case NonFatal(error) =>
        if isPaint then Options.catchError(error, hook.survivor.flatMap(_.vnode))
        else
          hook.cleanup = Some(() => throw error)
          deferred += hook
    unmountCleanups = deferred

  private def flushAfterPaintEffects(): Unit =
    while
      flushUnmountCleanups(isPaint = true)
      while afterPaintEffects.nonEmpty do
        val component = afterPaintEffects.dequeue()
        for hooks <- component.hooks if component.parentDom.isDefined do
          try
            runAll(hooks.pendingEffects)
            hooks.pendingEffects = ArrayBuffer.empty
          catch case NonFatal(error) =>
            hooks.pendingEffects = ArrayBuffer.empty
            Options.catchError(error, component.vnode.flatMap(_.parent))
      unmountCleanups.nonEmpty
    do ()

  private def afterPaint(queueLength: Int): Unit =
    if queueLength == 1 then Options.requestAnimationFrame(flushAfterPaintEffects)
