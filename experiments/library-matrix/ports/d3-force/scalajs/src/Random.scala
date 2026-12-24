// The random sources: lcg.js and jiggle.js of d3-force, and the driver's mulberry32.
package force

type Random = () => Double

def lcg(): Random =
  var s = 1.0
  () =>
    s = (1664525.0 * s + 1013904223.0) % 4294967296.0
    s / 4294967296.0

def jiggle(random: Random): Double = (random() - 0.5) * 1e-6

def mulberry32(seed: Int): Random =
  var state = seed
  () =>
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = (t ^ (t >>> 14)).toDouble
    (if bits < 0 then bits + 4294967296.0 else bits) / 4294967296.0
