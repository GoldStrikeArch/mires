// simulation.js of d3-force 3.0.1, without its timer and events: `alpha`, the named forces in
// insertion order, and `tick`.
package force

/** `forceSimulation(nodes).alphaDecay(alphaDecay).velocityDecay(velocityDecay)` */
class Simulation(private val nodes: Array<Node>, private val alphaDecay: Double, velocityDecay: Double) {
    var alpha = 1.0
        private set
    private val alphaTarget = 0.0
    private val velocityDecay = 1.0 - velocityDecay
    private val forces = LinkedHashMap<String, Force>()
    private val random = lcg()

    init {
        for (i in nodes.indices) {
            val node = nodes[i]
            node.index = i
            if (node.vx.isNaN() || node.vy.isNaN()) {
                node.vx = 0.0
                node.vy = 0.0
            }
        }
    }

    fun force(name: String, force: Force) {
        force.initialize(nodes, random)
        forces[name] = force
    }

    fun tick(iterations: Int) {
        val nodes = nodes
        val velocityDecay = velocityDecay
        for (k in 0 until iterations) {
            alpha += (alphaTarget - alpha) * alphaDecay
            for (force in forces.values) force.apply(alpha)
            for (node in nodes) {
                node.vx *= velocityDecay
                node.x += node.vx
                node.vy *= velocityDecay
                node.y += node.vy
            }
        }
    }
}
