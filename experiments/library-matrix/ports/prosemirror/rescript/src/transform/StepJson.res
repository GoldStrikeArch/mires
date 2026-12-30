// Steps to and from JSON.

open Step

let number = (n): JSON.t => Number(Int.toFloat(n))

let rec toJson = (step): JSON.t => {
  let json = dict{"stepType": JSON.String(Step.id(step))}
  let set = (name, value) => json->Dict.set(name, value)
  let setSlice = (slice, structure) => {
    if Slice.size(slice) > 0 {
      set("slice", Slice.toJson(slice))
    }
    if structure {
      set("structure", Boolean(true))
    }
  }
  switch step {
  | Replace({from, to, slice, structure}) =>
    set("from", number(from))
    set("to", number(to))
    setSlice(slice, structure)
  | ReplaceAround({from, to, gapFrom, gapTo, slice, insert, structure}) =>
    set("from", number(from))
    set("to", number(to))
    set("gapFrom", number(gapFrom))
    set("gapTo", number(gapTo))
    set("insert", number(insert))
    setSlice(slice, structure)
  | InlineMark({from, to, mark}) =>
    set("mark", Mark.toJson(mark))
    set("from", number(from))
    set("to", number(to))
  | MarkSet(steps) => set("steps", Array(steps->Array.map(step => toJson(InlineMark(step)))))
  | NodeMark({pos, mark}) =>
    set("pos", number(pos))
    set("mark", Mark.toJson(mark))
  | Attr({pos, attr, value}) =>
    set("pos", number(pos))
    set("attr", String(attr))
    set("value", value)
  | DocAttr({attr, value}) =>
    set("attr", String(attr))
    set("value", value)
  }
  Object(json)
}

let invalid = owner => Errors.range(`Invalid input for ${owner}.fromJSON`)

let isMarkStep = (json: JSON.t) =>
  switch json {
  | Object(dict{"stepType": JSON.String("addMark" | "removeMark")}) => true
  | _ => false
  }

let position = (json, name, owner) =>
  switch json->Dict.get(name) {
  | Some(JSON.Number(position)) => Float.toInt(position)
  | _ => invalid(owner)
  }

let readSlice = (schema, json) => schema->Slice.fromJson(json->Dict.get("slice"))
let readMark = (schema, json) => schema->Mark.fromJson(json->Dict.get("mark"))
let readStructure = json => json->Dict.get("structure") == Some(JSON.Boolean(true))

let readAttr = (json, owner) =>
  switch json->Dict.get("attr") {
  | Some(JSON.String(attr)) => attr
  | _ => invalid(owner)
  }

let readValue = json => json->Dict.get("value")->Option.getOr(JSON.Null)

let replace = (schema, json) => {
  let from = json->position("from", "ReplaceStep")
  let to = json->position("to", "ReplaceStep")
  Replace({from, to, slice: readSlice(schema, json), structure: readStructure(json)})
}

let replaceAround = (schema, json) => {
  let position = position(json, _, "ReplaceAroundStep")
  let from = position("from")
  let to = position("to")
  let gapFrom = position("gapFrom")
  let gapTo = position("gapTo")
  let insert = position("insert")
  let slice = readSlice(schema, json)
  ReplaceAround({from, to, gapFrom, gapTo, slice, insert, structure: readStructure(json)})
}

let readInlineMark = (change, owner, schema, json) => {
  let from = json->position("from", owner)
  let to = json->position("to", owner)
  {change, from, to, mark: readMark(schema, json)}
}

let readNodeMark = (change, owner, schema, json) => {
  let pos = json->position("pos", owner)
  NodeMark({change, pos, mark: readMark(schema, json)})
}

let addMark = (schema, json) => readInlineMark(Add, "AddMarkStep", schema, json)
let removeMark = (schema, json) => readInlineMark(Remove, "RemoveMarkStep", schema, json)

let markSet = (schema, json) => {
  let read = (step: JSON.t) =>
    switch step {
    | Object(dict{"stepType": JSON.String("addMark")} as step) => Some(addMark(schema, step))
    | Object(dict{"stepType": JSON.String("removeMark")} as step) => Some(removeMark(schema, step))
    | _ => None
    }
  switch json->Dict.get("steps") {
  | Some(JSON.Array(steps)) if steps->Array.every(isMarkStep) => MarkSet(steps->Array.filterMap(read))
  | _ => Errors.range("Invalid JSON for MarkSetStep")
  }
}

let attr = (_, json) => {
  let pos = json->position("pos", "AttrStep")
  Attr({pos, attr: json->readAttr("AttrStep"), value: readValue(json)})
}

let docAttr = (_, json) => DocAttr({
  attr: json->readAttr("DocAttrStep"),
  value: readValue(json),
})

/** The functions that read steps, by the id of the step. */
let decoders = dict{
  "replace": replace,
  "replaceAround": replaceAround,
  "addMark": (schema, json) => InlineMark(addMark(schema, json)),
  "removeMark": (schema, json) => InlineMark(removeMark(schema, json)),
  "markSet": markSet,
  "addNodeMark": (schema, json) => readNodeMark(Add, "AddNodeMarkStep", schema, json),
  "removeNodeMark": (schema, json) => readNodeMark(Remove, "RemoveNodeMarkStep", schema, json),
  "attr": attr,
  "docAttr": docAttr,
}

let fromJson = (schema, json: JSON.t) =>
  switch json {
  | Object(dict{"stepType": JSON.String(id)} as json) =>
    switch decoders->Dict.get(id) {
    | Some(decode) => decode(schema, json)
    | None => Errors.range(`No step type ${id} defined`)
    }
  | _ => invalid("Step")
  }
