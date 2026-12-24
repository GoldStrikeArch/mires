// The generator, the word lists, the rows and the reducer of js-framework-benchmark's keyed
// `react-hooks` entry (libraries/js-framework/reference.mjs).
package jsframework

import scala.scalajs.js

final class Mulberry32(seed: Int):
  private var state = seed

  def next(): Double =
    state += 0x6d2b79f5
    var t = (state ^ (state >>> 15)) * (1 | state)
    t = (t + (t ^ (t >>> 7)) * (61 | t)) ^ t
    val bits = (t ^ (t >>> 14)).toDouble
    (if bits < 0 then bits + 4294967296.0 else bits) / 4294967296.0

private var generator = Mulberry32(0)
private var nextId = 1
private var rows = 1000

def reset(seed: Int, firstId: Int, count: Int): Unit =
  generator = Mulberry32(seed)
  nextId = firstId
  rows = count

private def random(max: Int): Int = js.Math.round(generator.next() * 1000).toInt % max

private val Adjectives = js.Array("pretty", "large", "big", "small", "tall", "short", "long", "handsome", "plain",
  "quaint", "clean", "elegant", "easy", "angry", "crazy", "helpful", "mushy", "odd", "unsightly", "adorable",
  "important", "inexpensive", "cheap", "expensive", "fancy")
private val Colours = js.Array("red", "yellow", "blue", "green", "pink", "brown", "purple", "brown", "white", "black",
  "orange")
private val Nouns = js.Array("table", "chair", "house", "bbq", "desk", "car", "pony", "cookie", "sandwich", "burger",
  "pizza", "mouse", "keyboard")

final class Row(val id: Int, val label: String)
final class State(val data: js.Array[Row], val selected: Int)

enum Action:
  case Run, RunLots, Add, Update, Clear, SwapRows
  case Remove(id: Int)
  case Select(id: Int)

private def pick(words: js.Array[String]): String = words(random(words.length))

private def buildData(count: Int): js.Array[Row] =
  val data = new js.Array[Row](count)
  var i = 0
  while i < count do
    val id = nextId
    nextId += 1
    data(i) = Row(id, pick(Adjectives) + " " + pick(Colours) + " " + pick(Nouns))
    i += 1
  data

val initialState = State(js.Array(), 0)

def reducer(state: State, action: Action): State =
  val data = state.data
  val selected = state.selected
  action match
    case Action.Run     => State(buildData(rows), 0)
    case Action.RunLots => State(buildData(rows * 10), 0)
    case Action.Add     => State(data.concat(buildData(rows)), selected)
    case Action.Update =>
      val newData = data.jsSlice(0, data.length)
      var i = 0
      while i < newData.length do
        val r = newData(i)
        newData(i) = Row(r.id, r.label + " !!!")
        i += 10
      State(newData, selected)
    case Action.Clear => State(js.Array(), 0)
    case Action.SwapRows =>
      val newData = data.jsSlice(0, data.length)
      if data.length > rows - 2 then
        val d1 = newData(1)
        val d998 = newData(rows - 2)
        newData(1) = d998
        newData(rows - 2) = d1
      State(newData, selected)
    case Action.Remove(id) =>
      val index = data.indexWhere(_.id == id)
      State(data.jsSlice(0, index).concat(data.jsSlice(index + 1, data.length)), selected)
    case Action.Select(id) => State(data, id)
