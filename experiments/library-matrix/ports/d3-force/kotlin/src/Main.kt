// Entry of the Kotlin/JS port: the seeded program of libraries/d3-force/reference.mjs. The input
// is read in place through an external interface. `run` is a native ES module export through
// @JsExport.

import force.Center
import force.Collide
import force.Link
import force.LinkIds
import force.ManyBody
import force.Node
import force.PositionX
import force.PositionY
import force.Simulation
import force.mulberry32
import kotlin.math.floor

external interface Input {
    val seed: Int
    val salt: Double
    val nodes: Int
    val links: Int
    val world: Double
    val coincident: Int
    val ticks: Int
    val alphaDecay: Double
    val velocityDecay: Double
    val charge: Double
    val theta: Double
    val distanceMax: Double
    val distance: Double
    val linkIterations: Int
    val radius: Double
    val collideIterations: Int
    val gravity: Double
    val center: Boolean
}

@OptIn(ExperimentalJsExport::class)
@JsExport
fun run(input: Input): Array<Double> {
    val next = mulberry32(input.seed)
    fun int(n: Int): Int = floor(next() * n).toInt()
    val count = input.nodes
    val world = input.world
    val salt = input.salt
    val coincident = input.coincident
    val list = ArrayList<Node>()
    for (i in 0 until count) {
        val x = next() * world + salt
        val y = next() * world + salt
        list.add(if (coincident > 0 && i % coincident == 1) Node(list[i - 1].x, list[i - 1].y) else Node(x, y))
    }
    val nodes = list.toTypedArray()
    val links = ArrayList<LinkIds>()
    if (count > 0) for (i in 0 until input.links) links.add(LinkIds(int(count), int(count)))

    val simulation = Simulation(nodes, input.alphaDecay, input.velocityDecay)
    simulation.force(
        "charge",
        if (input.distanceMax > 0.0) ManyBody(input.charge, input.theta, input.distanceMax)
        else ManyBody(input.charge, input.theta),
    )
    if (input.links > 0) simulation.force("link", Link(links, input.distance, input.linkIterations))
    if (input.radius > 0.0) simulation.force("collide", Collide(input.radius, input.collideIterations))
    if (input.gravity > 0.0) {
        simulation.force("x", PositionX(salt, input.gravity))
        simulation.force("y", PositionY(salt, input.gravity))
    }
    if (input.center) simulation.force("center", Center(salt, salt))
    simulation.tick(input.ticks)

    val out = ArrayList<Double>()
    out.add(simulation.alpha)
    for (node in nodes) {
        out.add(node.x)
        out.add(node.y)
        out.add(node.vx)
        out.add(node.vy)
    }
    return out.toTypedArray()
}
