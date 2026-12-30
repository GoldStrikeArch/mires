// The seeded program of libraries/prosemirror/program.mjs.

/** One input of the corpus. */
type input = {
  seed: int,
  salt: int,
  blocks: int,
  edits: int,
  undo: int,
  rounds: int,
  burst: int,
  expressions: array<string>,
  probe: bool,
  detail: bool,
}

type detail = {
  start: JSON.t,
  steps: array<JSON.t>,
  rejections: array<string>,
  edited: JSON.t,
  middle: string,
  rebased: array<array<JSON.t>>,
  shared: JSON.t,
}

/** The numbers of a round, and whether both authors end with the same document. */
@unboxed
type roundValue = Count(int) | Same(bool)

type output = {
  expressions: array<string>,
  probes: array<string>,
  phases: array<array<int>>,
  operations: array<array<int>>,
  steps: array<int>,
  differences: array<Null.t<array<int>>>,
  restored: array<bool>,
  rounds: array<array<roundValue>>,
  hash: int,
  detail?: detail,
}

let describe = doc => {
  Node.check(doc)
  let content = Model.content(doc)
  let text =
    content->Fragment.textBetween(
      ~from=0,
      ~to=content.size,
      ~blockSeparator="\n",
      ~leafText="\ufffc",
    )
  [content.size, Fragment.childCount(content), Hash.node(0, doc), Hash.string(0, text)]
}

let difference = (a, b) => {
  let a = Model.content(a)
  let b = Model.content(b)
  switch (Diff.findStart(a, b, 0), Diff.findEnd(a, b, a.size, b.size)) {
  | (Some(start), Some((endA, endB))) => Null.make([start, endA, endB])
  | _ => Null.null
  }
}

let describeRound = ({first, sent, second, rebased, cursor, doc, equal}: Collaboration.round) =>
  [first, sent, second, rebased->Array.length, cursor]
  ->Array.concat(describe(doc))
  ->Array.map(count => Count(count))
  ->Array.concat([Same(equal)])

let run = (input: input): output => {
  let schema = Schema.make(~nodes=Specs.nodes, ~marks=Specs.marks)
  let generator: Generator.t = {
    schema,
    random: Random.make(input.seed),
    letters: Random.make(input.seed + input.salt),
  }
  let editing = Editing.make(generator)
  let expressions =
    input.expressions->Array.map(source =>
      Probes.message(() => ContentMatch.parse(source, schema.nodeTypes)->ContentMatch.toString)
    )
  let start = generator->Generator.document(input.blocks)
  let probes = input.probe ? generator->Probes.run(start) : []

  let author = Author.make(start)
  for _ in 1 to input.edits {
    editing->Editing.edit(author)
  }
  let edited = author.doc
  let saved = schema->Node.fromJson(Fragment.nodeToJson(edited))

  let tr = Transform.make(edited)
  let undone = tr->Author.replay(author.undoable, input.undo, Author.inverseOf)
  let middle = tr.doc
  tr->Author.replay(undone, undone->Array.length, Author.stepOf)->Array.ignore

  let shared = ref(tr.doc)
  let rounds = Array.fromInitializer(~length=input.rounds, _ => {
    let round = schema->Collaboration.collaborate(editing, shared.contents, input.burst)
    shared := round.doc
    round
  })
  let shared = shared.contents
  let history = author.log->Array.map(Author.stepOf)->Collaboration.compress

  let output = {
    expressions,
    probes,
    phases: [start, edited, middle]->Array.map(describe),
    operations: editing.tallies->Array.map(({applied, idle, rejected}) => [
      applied,
      idle,
      rejected,
    ]),
    steps: [
      author.log->Array.length,
      history->Array.length,
      author.undoable->Array.length,
      undone->Array.length,
    ],
    differences: [
      difference(start, edited),
      difference(edited, middle),
      difference(edited, shared),
    ],
    restored: [Fragment.equalNodes(saved, edited), Fragment.equalNodes(tr.doc, edited)],
    rounds: rounds->Array.map(describeRound),
    hash: editing.hash,
  }
  if input.detail {
    let detail = {
      start: Fragment.nodeToJson(start),
      steps: history->Array.map(StepJson.toJson),
      rejections: editing.rejections,
      edited: Fragment.nodeToJson(edited),
      middle: Fragment.nodeToString(middle),
      rebased: rounds->Array.map(({rebased}) => rebased->Array.map(StepJson.toJson)),
      shared: Fragment.nodeToJson(shared),
    }
    {...output, detail}
  } else {
    output
  }
}
