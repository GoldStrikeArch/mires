package program

import prosemirror.*

def mix(h: Int, v: Int): Int = h * 31 + v

def hashString(h: Int, s: String): Int = s.foldLeft(h)((h, char) => mix(h, char.toInt))

private def hashValue(h: Int, value: Json): Int = value match
  case Json.Num(value) => mix(h, value)
  case Json.Str(value) => hashString(h, value)
  case _ => mix(h, 7)

private def hashAttrs(h: Int, attrs: Attrs): Int =
  attrs.foldLeft(h) { case (h, (name, value)) => hashValue(hashString(h, name), value) }

private def hashMark(h: Int, mark: Mark): Int = hashAttrs(hashString(h, mark.markType.name), mark.attrs)

def hashNode(h: Int, node: Node): Int =
  val hash = node.marks.foldLeft(hashAttrs(hashString(h, node.nodeType.name), node.attrs))(hashMark)
  node match
    case node: TextNode => hashString(hash, node.text)
    case _ => hashFragment(hash, node.content)

private def hashFragment(h: Int, fragment: Fragment): Int = fragment.nodes.foldLeft(mix(h, fragment.childCount))(hashNode)

private def hashSlice(h: Int, slice: Slice): Int =
  mix(mix(hashFragment(h, slice.content), slice.openStart), slice.openEnd)

def hashStep(h: Int, step: Step): Int =
  val hash = step.getMap.ranges.foldLeft(hashString(h, step.id)) { (h, range) =>
    mix(mix(mix(h, range.start), range.oldSize), range.newSize)
  }
  step match
    case step: ReplaceStep => mix(mix(hashSlice(hash, step.slice), step.from), step.to)
    case step: ReplaceAroundStep => mix(mix(hashSlice(hash, step.slice), step.from), step.to)
    case step: InlineMarkStep => mix(mix(hashMark(hash, step.mark), step.from), step.to)
    case MarkSetStep(steps) => steps.foldLeft(hash)(hashStep)
    case AddNodeMarkStep(pos, mark) => mix(hashMark(hash, mark), pos)
    case RemoveNodeMarkStep(pos, mark) => mix(hashMark(hash, mark), pos)
    case AttrStep(_, attr, value) => hashValue(hashString(hash, attr), value)
    case DocAttrStep(attr, value) => hashValue(hashString(hash, attr), value)
