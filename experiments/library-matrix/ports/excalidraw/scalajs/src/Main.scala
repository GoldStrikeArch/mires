// Entry of the Scala.js port: the seeded program of libraries/excalidraw/program.mjs.

package program

import excalidraw.*

import scala.annotation.tailrec
import scala.collection.immutable.ArraySeq
import scala.collection.mutable
import scala.scalajs.js
import scala.scalajs.js.JSConverters.*
import scala.scalajs.js.annotation.JSExportTopLevel

/** One input of the corpus. */
@js.native
trait Input extends js.Object:
  val seed: Int = js.native
  val shapes: Int = js.native
  val steps: Int = js.native
  val spread: Double = js.native
  val marquee: Double = js.native
  val moves: Int = js.native
  val prefix: String = js.native
  val weights: js.Array[Int] = js.native
  val detail: Boolean = js.native

/** In the order of the weights. */
private enum Action:
  case Click, Marquee, Drag, Resize, Rotate, Group, Ungroup, Reorder, Create, Restyle, Remove, Undo, Redo

private def nextAction(random: Mulberry32, weights: js.Array[Int], total: Int): Action =
  @tailrec
  def choose(rest: Int, i: Int): Action =
    if rest >= weights(i) then choose(rest - weights(i), i + 1) else Action.fromOrdinal(i)
  choose(random.below(total), 0)

private def perform(action: Action, editor: Editor, history: History): ArraySeq[Element] =
  def recorded(elements: ArraySeq[Element]) =
    history.record()
    elements
  def travelled(hasMoved: Boolean) =
    if hasMoved then
      editor.clearSelection()
      editor.scene.visible
    else ArraySeq.empty[Element]
  action match
    case Action.Undo => travelled(history.undo())
    case Action.Redo => travelled(history.redo())
    case Action.Create => recorded(editor.create())
    case _ if editor.scene.visible.isEmpty => ArraySeq.empty
    case Action.Click => editor.click()
    case Action.Marquee => editor.marquee()
    case Action.Drag => recorded(editor.drag())
    case Action.Resize => recorded(editor.resize())
    case Action.Rotate => recorded(editor.rotate())
    case Action.Group => recorded(editor.group())
    case Action.Ungroup => recorded(editor.ungroup())
    case Action.Reorder => recorded(editor.reorder())
    case Action.Restyle => recorded(editor.restyle())
    case Action.Remove => recorded(editor.remove())

private def describe(element: Element): js.Dynamic =
  js.Dynamic.literal(
    id = element.id,
    `type` = element.kind.name,
    x = element.x,
    y = element.y,
    width = element.width,
    height = element.height,
    angle = element.angle,
    strokeColor = element.strokeColor,
    backgroundColor = element.backgroundColor,
    fillStyle = element.fillStyle,
    strokeWidth = element.strokeWidth,
    strokeStyle = element.strokeStyle.name,
    roughness = element.roughness,
    opacity = element.opacity,
    groupIds = element.groupIds.toJSArray,
    index = element.index.getOrElse(""),
    seed = element.seed,
    version = element.version,
    versionNonce = element.versionNonce,
    roundness = element.roundness.code,
    isDeleted = element.isDeleted,
    points = element.points.map(point => js.Array(point.x, point.y)).toJSArray,
  )

@JSExportTopLevel("run")
def run(input: Input): js.Object =
  Nonces.reseed(input.seed)
  val random = Mulberry32(input.seed)
  val generator = Generator(random, input.prefix, input.spread)
  val scene = Scene(ArraySeq.fill(input.shapes)(generator.element()))
  val history = History(scene)
  val editor = Editor(scene, random, generator, input)
  val total = input.weights.sum
  val counts = mutable.ArrayBuffer.empty[Int]
  val hashes = mutable.ArrayBuffer.empty[Int]
  for _ <- 0 until input.steps do
    val elements = perform(nextAction(random, input.weights, total), editor, history)
    counts += elements.length
    hashes += hashPlacements(elements)
  val bounds = ElementBounds.common(scene.visible)
  val (undo, redo) = history.depth
  val output = js.Dynamic.literal(
    counts = counts.toJSArray,
    hashes = hashes.toJSArray,
    hash = hashScene(scene.elements),
    visible = scene.visible.length,
    bounds = js.Array(bounds.minX, bounds.minY, bounds.maxX, bounds.maxY),
    history = js.Array(undo, redo),
  )
  if input.detail then
    output.elements = scene.elements.map(describe).toJSArray
    output.selection = editor.selected.map(_.id).toJSArray
  output
