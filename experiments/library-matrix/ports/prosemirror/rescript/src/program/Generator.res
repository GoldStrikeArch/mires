// Makes the random content of the program: `random` shapes it and `letters` fills in the text.

type t = {schema: Model.schema, random: Random.t, letters: Random.t}

let alphabet = "etaoinshrdlucmfwypvbgkjqxzéßя語"
let astral = ["😀", "🎉", "𝒳", "🦀"]

let level = n => dict{"level": StepJson.number(n)}
let order = n => dict{"order": StepJson.number(n)}
let nodeType = (generator, name) => generator.schema->Schema.nodeType(name)
let mark = (generator, name, ~attrs=?) =>
  generator.schema->Schema.markType(name)->Mark.create(~attrs?)
let link = (generator, n) =>
  generator->mark("link", ~attrs=dict{"href": JSON.String(`/${mod(n, 7)->Int.toString}`)})
let comment = (generator, n) =>
  generator->mark("comment", ~attrs=dict{"id": StepJson.number(mod(n, 5))})
let below = (generator, n) => generator.random->Random.below(n)

let write = (generator, count, ~lines=false) =>
  Array.fromInitializer(~length=count, i =>
    if mod(i, 6) == 5 {
      lines && mod(i, 4) == 1 ? "\n" : " "
    } else if mod(i + count, 17) == 3 {
      astral->Array.getUnsafe(generator.letters->Random.below(astral->Array.length))
    } else {
      alphabet->String.charAt(generator.letters->Random.below(alphabet->String.length))
    }
  )->Array.join("")

let node = (generator, name, ~attrs=?, children) =>
  generator.schema->Schema.node(name, ~attrs?, ~content=Fragment.fromArray(children))
let text = (generator, text, ~marks=?) => generator.schema->Schema.text(text, ~marks?)

let randomMarks = generator =>
  switch generator->below(16) {
  | 0 => [generator->mark("em")]
  | 1 => [generator->mark("strong")]
  | 2 => [generator->mark("strong"), generator->link(2)]
  | 3 => [generator->link(3)]
  | 4 => [generator->mark("code")]
  | 5 => [generator->comment(1), generator->comment(2)]
  | _ => []
  }

let image = generator => {
  let src = JSON.String(`/${generator->below(9)->Int.toString}`)
  let alt = generator->below(2) == 1 ? JSON.String(generator->write(4)) : Null
  generator->nodeType("image")->NodeType.create(~attrs=dict{"src": src, "alt": alt})
}

let randomInline = generator =>
  switch generator->below(12) {
  | 0 => image(generator)
  | 1 => generator->nodeType("hard_break")->NodeType.create
  | _ =>
    let content = generator->write(2 + generator->below(24))
    generator->text(content, ~marks=randomMarks(generator))
  }

let some = (length, make) => Array.fromInitializer(~length, _ => make())

let randomParagraph = generator =>
  generator->node("paragraph", some(1 + generator->below(4), () => randomInline(generator)))

let randomRow = generator => {
  let cell = () => generator->node("table_cell", [randomParagraph(generator)])
  generator->node("table_row", some(2, cell))
}

let rec randomBlock = (generator, depth) => {
  let someOf = (most, make) => some(1 + generator->below(most), make)
  switch generator->below(depth < 2 ? 12 : 6) {
  | 0 | 1 | 2 | 3 => randomParagraph(generator)
  | 4 =>
    let attrs = level(1 + generator->below(3))
    let content = generator->write(3 + generator->below(12))
    generator->node("heading", ~attrs, [generator->text(content)])
  | 5 =>
    let content = generator->write(8 + generator->below(30), ~lines=true)
    generator->node("code_block", [generator->text(content)])
  | 6 => generator->node("horizontal_rule", [])
  | 7 => generator->node("blockquote", someOf(2, () => generator->randomBlock(depth + 1)))
  | 8 | 9 => generator->node("bullet_list", someOf(4, () => generator->randomListItem(depth)))
  | 10 =>
    let attrs = order(1 + generator->below(9))
    generator->node("ordered_list", ~attrs, someOf(4, () => generator->randomListItem(depth)))
  | _ => generator->node("table", someOf(2, () => randomRow(generator)))
  }
}

and randomListItem = (generator, depth) => {
  let content = [randomParagraph(generator)]
  if generator->below(4) == 0 {
    content->Array.push(generator->randomBlock(depth + 1))
  }
  generator->node("list_item", content)
}

let document = (generator, blocks) =>
  blocks == 0
    ? generator->nodeType("doc")->NodeType.createAndFill->Option.getOrThrow
    : generator->node("doc", some(blocks, () => generator->randomBlock(0)))
