package preact

/** render.js: a container and what was rendered into it last. */
final class Root(container: DomNode):
  private var current: Option[VNode] = None

  def render(child: Child): Unit =
    Options.root.foreach(_(child, container))
    val old = current
    val root = VNode.create(FragmentElement(Child.Many(Seq(child))))
    current = Some(root)
    val commit = Commit()
    val oldDom = old.fold(Option(container.firstChild))(_.dom)
    diff(container, root, old, Map.empty, container.namespace, commit, oldDom)
    commit.run(root)
