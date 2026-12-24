package aliensignals

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native
trait Input extends js.Object {
  val seed: Int = js.native
  val salt: Int = js.native
  val width: Int = js.native
  val layers: Int = js.native
  val scopes: Int = js.native
  val effects: Int = js.native
  val steps: Int = js.native
  val writes: Int = js.native
  val churn: Int = js.native
  val detail: Boolean = js.native
}

final class Mulberry32(private var state: Int) {
  def next(): Double = {
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = (t ^ (t >>> 14)).toDouble
    (if (bits < 0) bits + 4294967296.0 else bits) / 4294967296.0
  }

  def int(n: Int): Int = (next() * n).toInt
}

/** The seeded program of `libraries/alien-signals/reference.mjs`. */
object Main {
  private def mix(hash: Int, value: Int): Int = hash * 31 + value

  @JSExportTopLevel("run")
  def run(input: Input): js.Array[js.Array[Int]] = {
    val signals = new Signals
    val random = new Mulberry32(input.seed)
    val offset = 16 * input.salt
    def value(): Int = random.int(1000) + offset
    val width = input.width
    var computes = 0
    var runs = 0
    var cleanups = 0
    var sink = 0

    val sources = new js.Array[Signal]()
    for (_ <- 0 until width) sources.push(signals.signal(value()))
    def write(): Unit = {
      val source = sources(random.int(width))
      source.write(value())
    }
    var layer = sources.map(_.read)
    for (_ <- 0 until input.layers) {
      val below = layer
      layer = new js.Array[js.Function0[Int]]()
      for (i <- 0 until width) {
        val a = below(i)
        val b = below(random.int(width))
        val c = below(random.int(width))
        val kind = random.int(4)
        layer.push(signals.computed { () =>
          computes += 1
          val x = a()
          if (kind == 0) { if ((x & 1) == 1) x + b() else x - c() }
          else if (kind == 1) x + b() + c()
          else if (kind == 2) x & 15
          else x + 1
        })
      }
    }
    val top = layer

    def watch(nested: Boolean): Unit = {
      val a = top(random.int(width))
      val b = top(random.int(width))
      val c = sources(random.int(width)).read
      signals.effect { () =>
        runs += 1
        sink = mix(sink, a() + b())
        if (nested) signals.effect { () =>
          runs += 1
          sink = mix(sink, c())
          null
        }
        () => cleanups += 1
      }
    }
    val effects = input.effects
    def group(): js.Function0[Unit] = signals.effectScope { () =>
      for (i <- 0 until effects) watch(i % 4 == 3)
    }

    val scopes = new js.Array[js.Function0[Unit]]()
    for (_ <- 0 until input.scopes) scopes.push(group())
    val out = new js.Array[js.Array[Int]]()
    val writes = input.writes
    val churn = input.churn
    val detail = input.detail
    for (step <- 0 until input.steps) {
      signals.startBatch()
      for (_ <- 0 until writes) write()
      signals.endBatch()
      write()
      if (churn > 0 && scopes.length > 0 && step % churn == churn - 1) {
        val index = random.int(scopes.length)
        val dispose = scopes(index)
        dispose()
        scopes(index) = group()
      }
      if (detail) out.push(js.Array(sink, computes, runs, cleanups))
    }
    var values = 0
    for (read <- top) values = mix(values, read())
    for (dispose <- scopes) dispose()
    sources(0).write(value())
    out.push(js.Array(sink, computes, runs, cleanups, values))
    out
  }
}
