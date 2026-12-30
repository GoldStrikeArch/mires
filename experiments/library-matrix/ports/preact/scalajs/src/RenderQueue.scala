package preact

import scala.collection.mutable

/** The render queue of component.js. */
object RenderQueue:
  private val queue = mutable.ArrayDeque.empty[Component[?, ?]]
  private var renderCount = 0

  def resetCount(): Unit = renderCount = 0

  def enqueue(component: Component[?, ?]): Unit =
    if !component.isDirty then
      component.isDirty = true
      queue += component
      if renderCount == 0 then Options.debounceRendering(process)
      renderCount += 1

  /** Flushes the queue in the order of depth, then of insertion. */
  private def process(): Unit =
    try
      var length = 1
      while queue.nonEmpty do
        Options.flushEffects.foreach(_())
        if queue.size > length then queue.sortInPlaceBy(_.vnode.fold(0)(_.depth))
        val component = queue.removeHead()
        length = queue.size
        if component.isDirty then
          for
            old <- component.vnode
            parentDom <- component.parentDom
          do render(component, old, parentDom)
    finally
      renderCount = queue.size
      if renderCount > 0 then Options.debounceRendering(process)

  private def render(component: Component[?, ?], old: VNode, parentDom: DomNode): Unit =
    val oldDom = old.dom
    val commit = Commit()
    val vnode = old.next
    Options.vnode.foreach(_(vnode))
    diff(
      parentDom, vnode, Some(old), component.globalContext, parentDom.namespace, commit,
      oldDom.orElse(old.domSibling))
    vnode.original = old.original
    for
      parent <- vnode.parent
      siblings <- parent.children
    do siblings(vnode.index) = Some(vnode)
    commit.run(vnode)
    old.parent = None
    old.dom = None
    if vnode.dom != oldDom then updateParentDom(vnode)

  /** The first DOM node of a component is also that of the components around it. */
  private def updateParentDom(vnode: VNode): Unit =
    var parent = vnode.parent.filter(_.component.isDefined)
    while parent.isDefined do
      parent.foreach(vnode => vnode.dom = vnode.siblings.flatten.flatMap(_.dom).headOption)
      parent = parent.flatMap(_.parent).filter(_.component.isDefined)
