// Entry of the Scala.js port: the seeded program of libraries/d3-force/reference.mjs. The input is
// read in place through a @js.native facade.
package force

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Double = js.native
  val nodes: Int = js.native
  val links: Int = js.native
  val world: Double = js.native
  val coincident: Int = js.native
  val ticks: Int = js.native
  val alphaDecay: Double = js.native
  val velocityDecay: Double = js.native
  val charge: Double = js.native
  val theta: Double = js.native
  val distanceMax: Double = js.native
  val distance: Double = js.native
  val linkIterations: Int = js.native
  val radius: Double = js.native
  val collideIterations: Int = js.native
  val gravity: Double = js.native
  val center: Boolean = js.native

object Main:
  @JSExportTopLevel("run")
  def run(input: Input): js.Array[Double] =
    val next = mulberry32(input.seed)
    def int(n: Int): Int = Math.floor(next() * n).toInt
    val count = input.nodes
    val world = input.world
    val salt = input.salt
    val coincident = input.coincident
    val nodes = js.Array[Node]()
    for i <- 0 until count do
      val x = next() * world + salt
      val y = next() * world + salt
      nodes.push(
        if coincident > 0 && i % coincident == 1 then Node(nodes(i - 1).x, nodes(i - 1).y) else Node(x, y)
      )
    val links = js.Array[LinkIds]()
    if count > 0 then for _ <- 0 until input.links do links.push(LinkIds(int(count), int(count)))

    val simulation = Simulation(nodes, input.alphaDecay, input.velocityDecay)
    simulation.force(
      "charge",
      if input.distanceMax > 0 then ManyBody(input.charge, input.theta, input.distanceMax)
      else ManyBody(input.charge, input.theta),
    )
    if input.links > 0 then simulation.force("link", Link(links, input.distance, input.linkIterations))
    if input.radius > 0 then simulation.force("collide", Collide(input.radius, input.collideIterations))
    if input.gravity > 0 then
      simulation.force("x", PositionX(salt, input.gravity))
      simulation.force("y", PositionY(salt, input.gravity))
    if input.center then simulation.force("center", Center(salt, salt))
    simulation.tick(input.ticks)

    val out = js.Array(simulation.alpha)
    nodes.foreach(node => out.push(node.x, node.y, node.vx, node.vy))
    out
