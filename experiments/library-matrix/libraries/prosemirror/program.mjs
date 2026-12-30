// The seeded program that the reference and every port run: an author's random editing session on a
// rich document, long undo and redo runs, and rounds of collaborative editing in which a second
// author's steps are rebased over the first author's. See CONTRACT.md.

const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}

const mix = (h, v) => (Math.imul(h, 31) + v) | 0
const hashString = (h, s) => {
  for (let i = 0; i < s.length; i++) h = mix(h, s.charCodeAt(i))
  return h
}
const hashValue = (h, value) =>
  value === null ? mix(h, 7) : typeof value == 'number' ? mix(h, value) : hashString(h, value)
const hashAttrs = (h, attrs) => {
  for (const name in attrs) h = hashValue(hashString(h, name), attrs[name])
  return h
}
const hashMarks = (h, marks) => {
  for (const mark of marks) h = hashAttrs(hashString(h, mark.type.name), mark.attrs)
  return h
}
const hashNode = (h, node) => {
  h = hashMarks(hashAttrs(hashString(h, node.type.name), node.attrs), node.marks)
  return node.isText ? hashString(h, node.text) : hashFragment(h, node.content)
}
const hashFragment = (h, fragment) => {
  h = mix(h, fragment.childCount)
  for (let i = 0; i < fragment.childCount; i++) h = hashNode(h, fragment.child(i))
  return h
}

const NODES = {
  doc: { content: 'block+', attrs: { version: { default: 0, validate: 'number' } } },
  paragraph: { content: 'inline*', group: 'block' },
  blockquote: { content: 'block+', group: 'block', defining: true },
  horizontal_rule: { group: 'block' },
  heading: {
    content: '(text | image)*',
    group: 'block',
    attrs: { level: { default: 1, validate: 'number' } },
    defining: true,
  },
  code_block: { content: 'text*', marks: '', group: 'block', code: true, defining: true },
  text: { group: 'inline' },
  image: {
    inline: true,
    group: 'inline',
    attrs: { src: { validate: 'string' }, alt: { default: null, validate: 'string|null' } },
  },
  hard_break: { inline: true, group: 'inline', linebreakReplacement: true },
  ordered_list: {
    content: 'list_item+',
    group: 'block',
    attrs: { order: { default: 1, validate: 'number' } },
  },
  bullet_list: { content: 'list_item+', group: 'block' },
  list_item: { content: 'paragraph block*', defining: true },
  table: { content: 'table_row+', group: 'block', isolating: true },
  table_row: { content: 'table_cell{2,3}' },
  table_cell: { content: 'block+', isolating: true },
}
const MARKS = {
  link: {
    attrs: { href: { validate: 'string' }, title: { default: null, validate: 'string|null' } },
    inclusive: false,
  },
  em: { group: 'format' },
  strong: { group: 'format' },
  code: { excludes: 'code format' },
  comment: { attrs: { id: { validate: 'number' } }, excludes: '', inclusive: false },
}

const LETTERS = Array.from('etaoinshrdlucmfwypvbgkjqxzéßя語')
const ASTRAL = ['😀', '🎉', '𝒳', '🦀']

// The operations of an edit and their weights, in percent.
const OPERATIONS = [
  ['type', 26],
  ['backspace', 12],
  ['deleteRange', 6],
  ['toggleMark', 10],
  ['split', 8],
  ['join', 6],
  ['wrap', 5],
  ['lift', 5],
  ['setBlockType', 5],
  ['paste', 5],
  ['insertNode', 3],
  ['setAttrs', 3],
  ['nodeMark', 1],
  ['move', 1],
  ['raw', 2],
  ['undo', 1],
  ['redo', 1],
]

export const createRun = (upstream) => {
  const {
    AttrStep, ContentMatch, Fragment, Node, ReplaceAroundStep, ReplaceStep, Schema, Slice, Step,
    StepMap, Transform, canJoin, canSplit, dropPoint, findWrapping, joinPoint, liftTarget,
  } = upstream

  return (input) => {
    const schema = new Schema({ nodes: NODES, marks: MARKS })
    const { nodes, marks } = schema
    const random = mulberry32(input.seed)
    const letters = mulberry32(input.seed + input.salt)
    const below = (n) => Math.floor(random() * n)
    const letterBelow = (n) => Math.floor(letters() * n)

    // ---- content

    const write = (count, lines) => {
      let text = ''
      for (let i = 0; i < count; i++) {
        if (i % 6 == 5) text += lines && i % 4 == 1 ? '\n' : ' '
        else if ((i + count) % 17 == 3) text += ASTRAL[letterBelow(ASTRAL.length)]
        else text += LETTERS[letterBelow(LETTERS.length)]
      }
      return text
    }
    const link = (n) => marks.link.create({ href: '/' + (n % 7) })
    const comment = (n) => marks.comment.create({ id: n % 5 })

    const someMarks = (n) => {
      switch (n) {
        case 0: return [marks.em.create()]
        case 1: return [marks.strong.create()]
        case 2: return [marks.strong.create(), link(n)]
        case 3: return [link(n)]
        case 4: return [marks.code.create()]
        case 5: return [comment(1), comment(2)]
        default: return []
      }
    }
    const image = () => {
      const src = '/' + below(9)
      return nodes.image.create({ src, alt: below(2) ? write(4, false) : null })
    }
    const inline = (count) => {
      const content = []
      for (let i = 0; i < count; i++) {
        const kind = below(12)
        if (kind == 0) content.push(image())
        else if (kind == 1) content.push(nodes.hard_break.create())
        else {
          const text = write(2 + below(24), false)
          content.push(schema.text(text, someMarks(below(16))))
        }
      }
      return content
    }
    const paragraph = () => schema.node('paragraph', null, inline(1 + below(4)))
    const listItem = (depth) => {
      const content = [paragraph()]
      if (!below(4)) content.push(block(depth + 1))
      return schema.node('list_item', null, content)
    }
    const block = (depth) => {
      const kind = below(depth < 2 ? 12 : 6)
      if (kind < 4) return paragraph()
      if (kind == 4) {
        const level = 1 + below(3)
        return schema.node('heading', { level }, schema.text(write(3 + below(12), false)))
      }
      if (kind == 5) return schema.node('code_block', null, schema.text(write(8 + below(30), true)))
      if (kind == 6) return schema.node('horizontal_rule')
      if (kind == 7) return schema.node('blockquote', null, list(1 + below(2), () => block(depth + 1)))
      if (kind < 10) return schema.node('bullet_list', null, list(1 + below(4), () => listItem(depth)))
      if (kind == 10) {
        const order = 1 + below(9)
        return schema.node('ordered_list', { order }, list(1 + below(4), () => listItem(depth)))
      }
      return schema.node('table', null, list(1 + below(2), () => {
        const cells = list(2, () => schema.node('table_cell', null, paragraph()))
        return schema.node('table_row', null, cells)
      }))
    }
    const list = (count, make) => {
      const items = []
      for (let i = 0; i < count; i++) items.push(make())
      return items
    }
    const buildDoc = () =>
      input.blocks
        ? schema.node('doc', null, list(input.blocks, () => block(0)))
        : schema.topNodeType.createAndFill()

    // ---- positions

    // Never splits a surrogate pair, like the selections an editor gets from the browser.
    const settle = (doc, pos) => {
      const $pos = doc.resolve(pos), offset = $pos.textOffset
      if (!offset) return pos
      const unit = $pos.parent.child($pos.index()).text.charCodeAt(offset)
      return unit >= 0xdc00 && unit < 0xe000 ? pos - 1 : pos
    }
    const after = (doc, from, distance) => settle(doc, Math.min(doc.content.size, from + Math.floor(distance)))
    const anywhere = (doc, at) => settle(doc, Math.floor(at * (doc.content.size + 1)))

    // A text selection starts and ends in textblocks.
    const copy = (doc, from, to, includeParents) =>
      doc.resolve(from).parent.inlineContent && doc.resolve(to).parent.inlineContent
        ? doc.slice(from, to, includeParents)
        : Slice.empty

    // ---- operations: each edits `tr`, or leaves it alone when it does not apply here

    const operations = {
      type(tr, { from, to, pick }) {
        const $from = tr.doc.resolve(from)
        const text = write(1 + (pick % 20), $from.parent.type.spec.code)
        if ($from.parent.inlineContent)
          tr.replaceWith(from, pick % 4 ? from : to, schema.text(text, $from.marks()))
        else tr.insert(from, schema.node('paragraph', null, schema.text(text)))
      },
      backspace(tr, { from, to }) {
        tr.delete(from, to)
      },
      deleteRange(tr, { from, to, far }) {
        tr.deleteRange(from, after(tr.doc, to, far * far * 120))
      },
      toggleMark(tr, { from, to, pick }) {
        const kind = pick % 6
        if (kind == 5) return tr.removeMark(from, to)
        const mark =
          kind == 0 ? link(pick) : kind == 1 ? comment(pick)
          : (kind == 2 ? marks.em : kind == 3 ? marks.strong : marks.code).create()
        if (!tr.doc.rangeHasMark(from, to, mark.type)) tr.addMark(from, to, mark)
        else tr.removeMark(from, to, pick & 64 ? mark.type : mark)
      },
      split(tr, { from, pick }) {
        const $from = tr.doc.resolve(from), depth = 1 + (pick % 2), type = { type: nodes.paragraph }
        const atEnd = $from.parentOffset == $from.parent.content.size
        const typesAfter =
          atEnd && $from.parent.type == nodes.heading ? (depth == 1 ? [type] : [null, type]) : undefined
        if (canSplit(tr.doc, from, depth, typesAfter)) tr.split(from, depth, typesAfter)
      },
      join(tr, { from, pick }) {
        if (pick % 3) {
          const point = joinPoint(tr.doc, from, pick & 8 ? 1 : -1)
          if (point != null) tr.join(point)
          return
        }
        const $from = tr.doc.resolve(from)
        if ($from.depth && canJoin(tr.doc, $from.before())) tr.join($from.before())
      },
      wrap(tr, { from, to, pick }) {
        const range = tr.doc.resolve(from).blockRange(tr.doc.resolve(to))
        if (!range) return
        const kind = pick % 3
        const type = kind == 0 ? nodes.blockquote : kind == 1 ? nodes.bullet_list : nodes.ordered_list
        const wrapping = findWrapping(range, type, kind == 2 ? { order: 1 + (pick % 9) } : null)
        if (wrapping) tr.wrap(range, wrapping)
      },
      lift(tr, { from, to, pick }) {
        const inList = (node) => node.childCount > 0 && node.firstChild.type == nodes.list_item
        const range = tr.doc.resolve(from).blockRange(tr.doc.resolve(to), pick % 4 ? undefined : inList)
        const target = range && liftTarget(range)
        if (target != null) tr.lift(range, target)
      },
      setBlockType(tr, { from, to, pick }) {
        const kind = pick % 3
        const type = kind == 0 ? nodes.paragraph : kind == 1 ? nodes.heading : nodes.code_block
        tr.setBlockType(from, to, type, kind == 1 ? { level: 1 + (pick % 4) } : null)
      },
      paste(tr, { from, to, span, far, pick }) {
        const start = anywhere(tr.doc, far)
        const slice = copy(tr.doc, start, after(tr.doc, start, span * 160), pick % 8 == 0)
        if (!slice.size) return
        if (pick & 16) tr.replace(from, to, slice)
        else tr.replaceRange(from, to, slice)
      },
      insertNode(tr, { from, to, pick }) {
        const kind = pick % 4
        const node =
          kind == 0 ? nodes.horizontal_rule.create()
          : kind == 1 ? image()
          : kind == 2 ? nodes.table.createAndFill()
          : schema.node('heading', { level: 2 }, schema.text(write(5, false)))
        tr.replaceRangeWith(from, pick & 16 ? to : from, node)
      },
      setAttrs(tr, { from, pick }) {
        const $from = tr.doc.resolve(from), value = 1 + (pick % 9)
        let depth = $from.depth
        while (depth > 0 && $from.node(depth).type != nodes.heading && $from.node(depth).type != nodes.ordered_list)
          depth--
        if (depth > 0) {
          const pos = $from.before(depth), heading = $from.node(depth).type == nodes.heading
          if (pick & 16) tr.setNodeAttribute(pos, heading ? 'level' : 'order', value)
          else tr.setNodeMarkup(pos, heading ? nodes.paragraph : nodes.bullet_list)
        } else if ($from.depth && pick & 32) {
          tr.setNodeMarkup($from.before(), nodes.heading, { level: value })
        } else {
          tr.setDocAttribute('version', pick & 64 ? value : 'x' + value)
        }
      },
      nodeMark(tr, { from, pick }) {
        let found = -1
        tr.doc.nodesBetween(from, Math.min(tr.doc.content.size, from + 400), (node, pos) => {
          if (found < 0 && pos >= from && node.type == nodes.image) found = pos
          return found < 0
        })
        if (found < 0) return
        const mark = pick % 3 ? comment(pick) : marks.em.create()
        if (!mark.isInSet(tr.doc.nodeAt(found).marks)) tr.addNodeMark(found, mark)
        else tr.removeNodeMark(found, pick & 64 ? mark.type : mark)
      },
      move(tr, { from, to, far }) {
        const slice = copy(tr.doc, from, to, false), target = anywhere(tr.doc, far)
        if (!slice.size) return
        const point = dropPoint(tr.doc, target, slice)
        tr.deleteRange(from, to)
        const pos = tr.mapping.map(point == null ? target : point)
        if (!slice.openStart && !slice.openEnd && slice.content.childCount == 1)
          tr.replaceRangeWith(pos, pos, slice.content.firstChild)
        else tr.replaceRange(pos, pos, slice)
      },
      // Steps that no command has checked, as a faulty or malicious peer would send them.
      raw(tr, { from, to, far, pick }) {
        const kind = pick % 4
        if (kind == 0) {
          const start = anywhere(tr.doc, far)
          const slice = tr.doc.slice(start, after(tr.doc, start, 30))
          tr.step(new ReplaceStep(from, to, slice, (pick & 16) > 0))
        } else if (kind == 1) {
          const end = after(tr.doc, to, far * 40), slice = new Slice(Fragment.from(nodes.blockquote.create()), 0, 0)
          tr.step(new ReplaceAroundStep(from, end, from, to, slice, 1, (pick & 16) > 0))
        } else if (kind == 2) {
          tr.split(from, Math.min(tr.doc.resolve(from).depth, 1 + ((pick >> 4) % 3)))
        } else {
          const node = tr.doc.nodeAt(from)
          if (!node || node.isText || node.type == nodes.heading) tr.step(new AttrStep(from, 'level', 'x'))
        }
      },
    }

    // ---- authors

    const stats = OPERATIONS.map(() => [0, 0, 0])
    const rejections = []
    let hash = 0

    const open = (doc) => ({ doc, cursor: 0, anchors: [0, 0, 0, 0], log: [], done: [], undone: [] })

    // Applies `count` entries of the history, latest first, and returns them.
    const replay = (tr, stack, count, direction) => {
      const entries = stack.slice(Math.max(0, stack.length - count)).reverse()
      for (const entry of entries) tr.step(entry[direction])
      return entries
    }

    // Upstream checks the nodes along the edges of a replacement only. When it closes an open node of a
    // slice, the result can have invalid content, and undoing that step would fail later.
    const validate = (tr, range) => {
      if (range) tr.doc.nodesBetween(range.from, range.to, (node) => node.type.checkContent(node.content))
    }

    const commit = (author, tr, from) => {
      const range = tr.changedRange()
      validate(tr, range)
      const entries = tr.steps.map((step, i) => ({ step, inverted: step.invert(tr.docs[i]) }))
      for (const { step, inverted } of entries) {
        hash = hashStep(hashStep(hash, step), inverted)
        author.log.push({ step, inverted })
      }
      const composed = tr.mapping.maps.reduce((a, b) => a.compose(b), StepMap.empty)
      composed.forEach((oldStart, oldEnd, newStart, newEnd) => {
        hash = mix(mix(mix(mix(hash, oldStart), oldEnd), newStart), newEnd)
      })
      author.anchors = author.anchors.map((pos, i) => {
        const result = tr.mapping.mapResult(pos, i % 2 ? 1 : -1)
        const flags =
          (result.deleted ? 1 : 0) + (result.deletedBefore ? 2 : 0) +
          (result.deletedAfter ? 4 : 0) + (result.deletedAcross ? 8 : 0)
        hash = mix(mix(hash, result.pos), flags)
        return result.deleted ? from : result.pos
      })
      author.cursor = range ? range.to : from
      hash = mix(mix(hash, tr.mapping.invert().map(author.cursor, -1)), tr.doc.content.size)
      author.doc = tr.doc
      return entries
    }

    const edit = (author) => {
      let roll = below(100), operation = 0
      while (roll >= OPERATIONS[operation][1]) roll -= OPERATIONS[operation++][1]
      const jump = random(), at = random(), span = random(), far = random(), pick = below(0x10000)
      const { doc } = author, size = doc.content.size, name = OPERATIONS[operation][0]
      const near = Math.max(0, Math.min(size, author.cursor + Math.floor(at * 41) - 20))
      const from = jump < 0.2 ? anywhere(doc, at) : settle(doc, near)
      const to = after(doc, from, span * span * 24)
      const tr = new Transform(doc)
      try {
        if (name == 'undo' || name == 'redo') {
          const undo = name == 'undo'
          const entries = replay(tr, undo ? author.done : author.undone, 1 + (pick % 16), undo ? 'inverted' : 'step')
          commit(author, tr, from)
          const source = undo ? author.done : author.undone, target = undo ? author.undone : author.done
          source.length -= entries.length
          target.push(...entries)
          stats[operation][entries.length ? 0 : 1]++
        } else {
          operations[name](tr, { from, to, span, far, pick })
          if (tr.docChanged) {
            author.done.push(...commit(author, tr, from))
            author.undone = []
          }
          stats[operation][tr.docChanged ? 0 : 1]++
        }
      } catch (error) {
        if (error instanceof TypeError) throw error
        stats[operation][2]++
        hash = hashString(hash, error.message)
        if (input.detail) rejections.push(error.message)
      }
    }

    const hashStep = (h, step) => {
      const map = step.getMap()
      h = hashString(h, step.jsonID)
      for (const n of map.ranges) h = mix(h, n)
      if (step.slice) h = mix(mix(hashFragment(h, step.slice.content), step.slice.openStart), step.slice.openEnd)
      if (step.mark) h = hashMarks(h, [step.mark])
      if (step.steps) for (const inner of step.steps) h = hashStep(h, inner)
      else if (step.attr) h = hashValue(hashString(h, step.attr), step.value)
      else if (step.pos != null) h = mix(h, step.pos)
      else h = mix(mix(h, step.from), step.to)
      return h
    }

    const describe = (doc) => {
      doc.check()
      const { size } = doc.content
      return [size, doc.childCount, hashNode(0, doc), hashString(0, doc.textBetween(0, size, '\n', '\ufffc'))]
    }
    const difference = (a, b) => {
      const start = a.content.findDiffStart(b.content), end = a.content.findDiffEnd(b.content)
      return start == null ? null : [start, end.a, end.b]
    }

    // ---- collaboration, as prosemirror-collab does it

    const compress = (steps) => {
      const result = []
      for (const step of steps) {
        const merged = result.length ? result[result.length - 1].merge(step) : null
        if (merged) result[result.length - 1] = merged
        else result.push(step)
      }
      return result
    }

    const rebase = (entries, over, tr) => {
      for (let i = entries.length - 1; i >= 0; i--) tr.step(entries[i].inverted)
      for (const step of over) tr.step(step)
      const result = []
      for (let i = 0, mapFrom = entries.length; i < entries.length; i++) {
        const mapped = entries[i].step.map(tr.mapping.slice(mapFrom))
        mapFrom--
        if (mapped && !tr.maybeStep(mapped).failed) {
          tr.mapping.setMirror(mapFrom, tr.steps.length - 1)
          result.push(mapped)
        }
      }
      return result
    }

    const collaborate = (base) => {
      const first = open(base), second = open(base)
      for (let i = 0; i < input.burst; i++) edit(first)
      for (let i = 0; i < input.burst; i++) edit(second)
      const sent = compress(first.log.map((entry) => entry.step)).map((step) => Step.fromJSON(schema, step.toJSON()))
      const tr = new Transform(second.doc)
      const rebased = rebase(second.log, sent, tr)
      for (const step of rebased) hash = hashStep(hash, step)
      const received = new Transform(first.doc)
      for (const step of rebased) received.step(step)
      const cursor = tr.mapping.map(second.cursor)
      rounds.push([
        first.log.length, sent.length, second.log.length, rebased.length, cursor,
        ...describe(tr.doc), received.doc.eq(tr.doc),
      ])
      if (input.detail) rebasedSteps.push(rebased.map((step) => step.toJSON()))
      return tr.doc
    }

    // ---- error paths

    const message = (run) => {
      try {
        return String(run())
      } catch (error) {
        if (error instanceof TypeError) throw error
        return error.message
      }
    }
    const probe = (doc) => {
      const { size } = doc.content, p = schema.node('paragraph', null, schema.text('a"b\n😀'))
      const deep = new Slice(Fragment.from(schema.node('blockquote', null, p)), 2, 2)
      return [
        () => schema.node('nope'),
        () => schema.text(''),
        () => nodes.text.create(),
        () => nodes.image.create(),
        () => nodes.image.create({ src: 5 }),
        () => nodes.image.create({ src: '/', alt: false }),
        () => marks.comment.create({}).type.name,
        () => schema.node('paragraph', null, p),
        () => schema.node('code_block', null, [schema.text('x', [marks.em.create()]), schema.text('y')]),
        () => doc.resolve(size + 1),
        () => doc.resolve(size),
        () => doc.resolve(0).before(),
        () => doc.resolve(0).after(),
        () => doc.nodeAt(size + 3),
        () => doc.replace(0, 0, deep),
        () => doc.replace(0, 0, new Slice(Fragment.from(p), 0, 1)),
        () => deep,
        () => deep.eq(Slice.fromJSON(schema, deep.toJSON())),
        () => Slice.maxOpen(deep.content),
        () => new Transform(doc).setBlockType(0, size, nodes.blockquote).doc,
        () => new Transform(doc).setNodeMarkup(0, nodes.table).doc,
        () => new Transform(doc).step(new ReplaceStep(0, size, Slice.empty)).doc,
        () => Node.fromJSON(schema, null),
        () => Node.fromJSON(schema, { type: 'text' }),
        () => Node.fromJSON(schema, { type: 'nope' }),
        () => Node.fromJSON(schema, { type: 'paragraph', content: 'x' }),
        () => Node.fromJSON(schema, { type: 'paragraph', marks: 'x' }),
        () => Node.fromJSON(schema, { type: 'text', text: 'x', marks: [{ type: 'nope' }] }),
        () => Node.fromJSON(schema, { type: 'heading', attrs: { level: '1' } }),
        () => Node.fromJSON(schema, { type: 'heading', attrs: { level: 4 }, content: [{ type: 'text', text: 'x' }] }),
        () => Step.fromJSON(schema, {}),
        () => Step.fromJSON(schema, { stepType: 'nope' }),
        () => Step.fromJSON(schema, { stepType: 'replace', from: '1', to: 2 }),
        () => Step.fromJSON(schema, { stepType: 'replaceAround', from: 1, to: 2 }),
        () => Step.fromJSON(schema, { stepType: 'addMark', from: 1 }),
        () => Step.fromJSON(schema, { stepType: 'attr', pos: 1 }),
        () => Step.fromJSON(schema, { stepType: 'markSet', steps: [{ stepType: 'attr' }] }),
      ].map(message)
    }

    // ---- the session

    const rounds = [], rebasedSteps = [], phases = []
    const expressions = input.expressions.map((source) => message(() => ContentMatch.parse(source, nodes)))
    const start = buildDoc()
    phases.push(describe(start))
    const probes = input.probe ? probe(start) : []

    const author = open(start)
    for (let i = 0; i < input.edits; i++) edit(author)
    const edited = author.doc
    phases.push(describe(edited))
    const saved = Node.fromJSON(schema, edited.toJSON())

    const tr = new Transform(edited)
    const undone = replay(tr, author.done, input.undo, 'inverted')
    const middle = tr.doc
    phases.push(describe(middle))
    replay(tr, undone, undone.length, 'step')

    let shared = tr.doc
    for (let i = 0; i < input.rounds; i++) shared = collaborate(shared)
    const history = compress(author.log.map((entry) => entry.step))

    const result = {
      expressions,
      probes,
      phases,
      operations: stats,
      steps: [author.log.length, history.length, author.done.length, undone.length],
      differences: [difference(start, edited), difference(edited, middle), difference(edited, shared)],
      restored: [saved.eq(edited), tr.doc.eq(edited)],
      rounds,
      hash,
    }
    if (input.detail) {
      result.detail = {
        start: start.toJSON(),
        steps: history.map((step) => step.toJSON()),
        rejections,
        edited: edited.toJSON(),
        middle: middle.toString(),
        rebased: rebasedSteps,
        shared: shared.toJSON(),
      }
    }
    return result
  }
}
