// Invalid calls, slices and JSON.

open Model

/** The value as text, or the message of the exception that it ends with. */
let message = run =>
  try run() catch {
  | Errors.RangeError(message)
  | Errors.ReplaceError(message)
  | Errors.ValidationError(message)
  | Errors.TransformError(message) => message
  }

let run = (generator: Generator.t, doc) => {
  let {schema} = generator
  let size = Commands.size(doc)
  let node = (name, children) => generator->Generator.node(name, children)
  let text = (text, ~marks=?) => generator->Generator.text(text, ~marks?)
  let nodeType = name => generator->Generator.nodeType(name)
  let show = Fragment.nodeToString
  let showInt = n => n->Int.toString

  let p = node("paragraph", [text("a\"b\n😀")])
  let deep: Slice.t = {
    content: Fragment.fromNode(node("blockquote", [p])),
    openStart: 2,
    openEnd: 2,
  }
  let edited = edit => {
    let tr = Transform.make(doc)
    edit(tr)
    show(tr.doc)
  }
  let createImage = (~attrs=?) => show(nodeType("image")->NodeType.create(~attrs?))
  let readNode = json => show(schema->Node.fromJson(json))
  let readStep = json => Step.id(schema->StepJson.fromJson(Object(json)))
  let start = () => doc->ResolvedPos.resolve(0)
  let one = JSON.Number(1.)
  let two = JSON.Number(2.)

  [
    () => show(node("nope", [])),
    () => show(text("")),
    () => show(nodeType("text")->NodeType.create),
    () => createImage(),
    () => createImage(~attrs=dict{"src": Number(5.)}),
    () => createImage(~attrs=dict{"src": String("/"), "alt": Boolean(false)}),
    () => Generator.mark(generator, "comment", ~attrs=dict{}).markType.name,
    () => show(node("paragraph", [p])),
    () =>
      show(node("code_block", [text("x", ~marks=[generator->Generator.mark("em")]), text("y")])),
    () => ResolvedPos.toString(doc->ResolvedPos.resolve(size + 1)),
    () => ResolvedPos.toString(doc->ResolvedPos.resolve(size)),
    () => showInt(start()->ResolvedPos.before(0)),
    () => showInt(start()->ResolvedPos.after(0)),
    () => doc->Node.nodeAt(size + 3)->Option.mapOr("null", show),
    () => show(doc->Replace.replace(0, 0, deep)),
    () => show(doc->Replace.replace(0, 0, {...Slice.fromNode(p), openEnd: 1})),
    () => Slice.toString(deep),
    () => {
      let copy = schema->Slice.fromJson(Some(Slice.toJson(deep)))
      Slice.equal(deep, copy) ? "true" : "false"
    },
    () => Slice.toString(Slice.maxOpen(deep.content)),
    () => edited(tr => tr->Structure.setBlockType(0, size, nodeType("blockquote"))),
    () => edited(tr => tr->Structure.setNodeMarkup(0, nodeType("table"))),
    () => edited(tr => tr->Transform.step(Step.replace(0, size, Slice.empty))),
    () => readNode(Null),
    () => readNode(Object(dict{"type": String("text")})),
    () => readNode(Object(dict{"type": String("nope")})),
    () => readNode(Object(dict{"type": String("paragraph"), "content": String("x")})),
    () => readNode(Object(dict{"type": String("paragraph"), "marks": String("x")})),
    () =>
      readNode(
        Object(
          dict{
            "type": String("text"),
            "text": String("x"),
            "marks": Array([Object(dict{"type": String("nope")})]),
          },
        ),
      ),
    () =>
      readNode(
        Object(dict{"type": String("heading"), "attrs": Object(dict{"level": String("1")})}),
      ),
    () =>
      readNode(
        Object(
          dict{
            "type": String("heading"),
            "attrs": Object(Generator.level(4)),
            "content": Array([Object(dict{"type": String("text"), "text": String("x")})]),
          },
        ),
      ),
    () => readStep(dict{}),
    () => readStep(dict{"stepType": String("nope")}),
    () => readStep(dict{"stepType": String("replace"), "from": String("1"), "to": two}),
    () => readStep(dict{"stepType": String("replaceAround"), "from": one, "to": two}),
    () => readStep(dict{"stepType": String("addMark"), "from": one}),
    () => readStep(dict{"stepType": String("attr"), "pos": one}),
    () => {
      let inner = JSON.Object(dict{"stepType": String("attr")})
      readStep(dict{"stepType": String("markSet"), "steps": Array([inner])})
    },
  ]->Array.map(message)
}
