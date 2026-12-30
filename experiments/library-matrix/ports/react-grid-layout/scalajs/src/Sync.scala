// react/utils: comparing layouts and keeping one in step with the grid's children.
package gridlayout

import scala.scalajs.js

private def isSameNumber(a: Double, b: Double): Boolean = a == b || (a.isNaN && b.isNaN)

private def isSameHandles(a: js.UndefOr[js.Array[Handle]], b: js.UndefOr[js.Array[Handle]]): Boolean =
  a.isDefined == b.isDefined && a.forall(handles => pairwise(handles, b.get)(_ == _))

private def isSameItem(a: LayoutItem, b: LayoutItem, ignoreMoved: Boolean): Boolean =
  (a eq b) || a.i == b.i && isSameNumber(a.x, b.x) && isSameNumber(a.y, b.y) && isSameNumber(a.w, b.w) &&
    isSameNumber(a.h, b.h) && a.limits == b.limits && (ignoreMoved || a.moved == b.moved) && a.isStatic == b.isStatic &&
    a.isDraggable == b.isDraggable && a.isResizable == b.isResizable && isSameHandles(a.resizeHandles, b.resizeHandles) &&
    a.constraints == b.constraints && a.isBounded == b.isBounded

private inline def pairwise[A](a: js.Array[A], b: js.Array[A])(inline isSame: (A, A) => Boolean): Boolean =
  (a eq b) || a.length == b.length && {
    var n = 0
    while n < a.length && isSame(a(n), b(n)) do n += 1
    n == a.length
  }

def isEqualLayout(a: Layout, b: Layout): Boolean = pairwise(a, b)(isSameItem(_, _, ignoreMoved = false))
def isSameLayout(a: Layout, b: Layout): Boolean = pairwise(a, b)(isSameItem(_, _, ignoreMoved = true))
def isSamePositions(a: Layout, b: Layout): Boolean = pairwise(a, b) { (a, b) =>
  a.i == b.i && a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h && a.moved == b.moved && a.isStatic == b.isStatic
}

def isSameChildren(a: Children, b: Children): Boolean =
  def keys(children: Children) = React.Children.toArray(children).asInstanceOf[js.Array[Element]]
  pairwise(keys(a), keys(b))(_.key == _.key)

def indexById(layout: Layout): JsMap[String, LayoutItem] =
  val map = JsMap[String, LayoutItem]()
  for item <- layout if !map.has(item.i) do map.set(item.i, item)
  map

private def forEachChild(children: Children)(visit: (String, Element) => Unit): Unit =
  React.Children.forEach(
    children,
    child =>
      if React.isValidElement(child) then
        val element = child.asInstanceOf[Element]
        val key = element.key
        if key != null then visit(key, element)
  )

/** The items of `initial` in the order of the children. A child without one is placed by its
  * `data-grid`, or below the others.
  */
def synchronize(initial: Layout, children: Children, cols: Double, maxRows: Double, compactor: Compactor): Layout =
  val existing = indexById(initial)
  val layout = js.Array[LayoutItem]()
  forEachChild(children) { (i, child) =>
    val found = existing.get(i)
    val grid = child.props.`data-grid`
    layout.push(
      if found.isDefined then found.get.copy()
      else if grid.isDefined then
        val authored = grid.get
        val item = LayoutItem(i, authored.x, authored.y, authored.w, authored.h, authored.limits)
        boundLayout(js.Array(item), cols, maxRows)(0)
      else LayoutItem(i, 0, bottom(layout), 1, 1)
    )
  }
  compactor.compact(correctBounds(layout, cols), cols)

/** The current layout within new bounds, with the size limits its items were authored with. */
def rebound(state: Layout, authored: Layout, children: Children, cols: Double, maxRows: Double): Layout =
  val fromProps = indexById(authored)
  val fromChildren = JsMap[String, Limits]()
  forEachChild(children)((key, child) => child.props.`data-grid`.foreach(grid => fromChildren.set(key, grid.limits)))
  val unbounded = state.map { item =>
    fromProps.get(item.i).map(_.limits).orElse(fromChildren.get(item.i)).fold(item)(limits => item.copy(limits = limits))
  }
  boundLayout(unbounded, cols, maxRows)
