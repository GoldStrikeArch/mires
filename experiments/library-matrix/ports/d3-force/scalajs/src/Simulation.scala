// simulation.js of d3-force 3.0.1, without its timer and events: `alpha`, the named forces in
// insertion order, and `tick`.
package force

import scala.collection.mutable
import scala.scalajs.js

/** `forceSimulation(nodes).alphaDecay(alphaDecay).velocityDecay(velocityDecay)` */
final class Simulation(nodes: js.Array[Node], alphaDecay: Double, velocityDecay: Double):
  var alpha = 1.0
  private val alphaTarget = 0.0
  private val velocityKept = 1 - velocityDecay
  private val forces = mutable.LinkedHashMap.empty[String, Force]
  private val random = lcg()

  locally {
    var i = 0
    while i < nodes.length do
      val node = nodes(i)
      node.index = i
      if node.vx.isNaN || node.vy.isNaN then
        node.vx = 0
        node.vy = 0
      i += 1
  }

  def force(name: String, force: Force): Unit =
    force.initialize(nodes, random)
    forces(name) = force

  def tick(iterations: Int): Unit =
    var k = 0
    while k < iterations do
      alpha += (alphaTarget - alpha) * alphaDecay
      forces.valuesIterator.foreach(_(alpha))
      var i = 0
      while i < nodes.length do
        val node = nodes(i)
        node.vx *= velocityKept
        node.x += node.vx
        node.vy *= velocityKept
        node.y += node.vy
        i += 1
      k += 1
