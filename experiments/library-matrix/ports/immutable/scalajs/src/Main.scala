// The seeded program of libraries/immutable/reference.mjs. The input is read in place through a
// @js.native facade.
package immutable

import scala.scalajs.js
import scala.scalajs.js.annotation.JSExportTopLevel

@js.native trait Input extends js.Object:
  val seed: Int = js.native
  val salt: Int = js.native
  val keyStyle: String = js.native
  val stride: Int = js.native
  val keys: Int = js.native
  val mapOps: Int = js.native
  val listOps: Int = js.native
  val keep: Int = js.native
  val detail: Boolean = js.native

/** mulberry32 */
final class Random(private var state: Int):
  def next(): Double =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    t = t ^ (t >>> 14)
    (if t < 0 then t + 4294967296.0 else t.toDouble) / 4294967296.0

  def int(n: Int): Int = (next() * n).toInt

object Main:
  type Rows = js.Array[js.Array[Int]]

  private def mix(hash: Int, value: Int): Int = hash * 31 + value

  private def textHash(text: String): Int =
    var hash = 0
    var i = 0
    while i < text.length do
      hash = mix(hash, text.charAt(i))
      i += 1
    hash

  private def runMap[K: KeyType](input: Input, key: Int => K, keyHash: K => Int, random: Random, out: Rows): Unit =
    val keep = input.keep
    val detail = input.detail
    val keyCount = input.keys
    def randomKey(): K = key(random.int(keyCount))
    var map = ImmutableMap.empty[K]
    val versions = js.Array[ImmutableMap[K]]()
    var found = 0
    for i <- 0 until input.mapOps do
      val r = random.next()
      if r < 0.6 then map = map.set(randomKey(), i)
      else if r < 0.8 then map = map.remove(randomKey())
      else if r < 0.95 then found = mix(found, map.get(randomKey(), -1))
      else if r < 0.99 then map = map.update(randomKey(), 0)(_ + 1)
      else
        map = map.withMutations(draft =>
          for j <- 0 until 32 do if j % 4 == 3 then draft.remove(randomKey()) else draft.set(randomKey(), i + j)
        )
      if keep > 0 && i % keep == 0 then versions.push(map)
      if detail then out.push(js.Array(map.size, found))
    versions.push(map)
    for version <- versions do
      var hits = 0
      for _ <- 0 until 16 do if version.has(randomKey()) then hits += 1
      out.push(js.Array(version.size, hits))
    var order = 0
    map.foreach((value, k) => order = mix(mix(order, keyHash(k)), value))
    out.push(js.Array(map.size, found, order))

  private def runList(input: Input, random: Random, out: Rows): Unit =
    val keep = input.keep
    val detail = input.detail
    val salt = input.salt
    var list = ImmutableList.empty
    val versions = js.Array[ImmutableList]()
    var found = 0
    for i <- 0 until input.listOps do
      val r = random.next()
      if r < 0.5 then list = list.push(i + salt)
      else if r < 0.75 then
        if list.size > 0 then list = list.set(random.int(list.size), i - salt)
      else if r < 0.9 then found = mix(found, if list.size > 0 then list.get(random.int(list.size), -1) else -1)
      else if r < 0.94 then list = list.pop()
      else if r < 0.97 then list = list.unshift(-i - salt)
      else if r < 0.99 then list = list.shift()
      else if r < 0.995 then list = list.slice(random.int(3), list.size - random.int(3))
      else list = list.withMutations(draft => for j <- 0 until 32 do draft.push(i + j))
      if keep > 0 && i % keep == 0 then versions.push(list)
      if detail then out.push(js.Array(list.size, found))
    versions.push(list)
    for version <- versions do
      var sample = 0
      for _ <- 0 until 16 do
        sample = mix(sample, if version.size > 0 then version.get(random.int(version.size), -1) else -1)
      out.push(js.Array(version.size, sample))
    var order = 0
    list.foreach(value => order = mix(order, value))
    out.push(js.Array(list.size, found, order))

  @JSExportTopLevel("run")
  def run(input: Input): Rows =
    val random = Random(input.seed)
    val out: Rows = js.Array()
    val salt = input.salt
    input.keyStyle match
      case "int" =>
        val stride = input.stride
        runMap[Int](input, n => n * stride + salt, identity, random, out)
      case "collide" =>
        // Every key has the same length and the same hash: "Aa" and "BB" hash alike.
        def key(n: Int): String =
          var text = s"s$salt-"
          for bit <- 0 until 8 do text += (if ((n >> bit) & 1) != 0 then "BB" else "Aa")
          text
        runMap[String](input, key, textHash, random, out)
      case _ => runMap[String](input, n => "k" + (n.toLong + salt.toLong), textHash, random, out)
    runList(input, random, out)
    out
