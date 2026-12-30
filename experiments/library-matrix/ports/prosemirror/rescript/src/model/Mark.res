open Model

let equal = (a: mark, b: mark) =>
  a === b || (a.markType === b.markType && Attributes.equal(a.attrs, b.attrs))
let sameSet = (a, b) => a === b || a->Array.equal(b, equal)
let isInSet = (mark, set) => set->Array.some(equal(mark, _))
let typeIsInSet = (markType, set) => set->Array.some(mark => mark.markType === markType)
let excludes = (markType, other) => markType.excluded->Array.includes(other)

/** The set with `mark` added, in the order of the schema and without the marks it excludes. */
let addToSet = (mark, set) => {
  let {markType} = mark
  let added = []
  let rec add = (i, placed) =>
    switch set->Array.get(i) {
    | None =>
      if !placed {
        added->Array.push(mark)
      }
      added
    | Some(other) if equal(mark, other) => set
    | Some(other) if excludes(markType, other.markType) => add(i + 1, placed)
    | Some(other) if excludes(other.markType, markType) => set
    | Some(other) =>
      let places = !placed && other.markType.rank > markType.rank
      if places {
        added->Array.push(mark)
      }
      added->Array.push(other)
      add(i + 1, placed || places)
    }
  add(0, false)
}

let removeFromSet = (mark, set) =>
  isInSet(mark, set) ? set->Array.filter(other => !equal(mark, other)) : set

let setFrom = marks =>
  switch marks {
  | [] => noMarks
  | [_] => marks
  | _ => marks->Array.toSorted((a, b) => Int.compare(a.markType.rank, b.markType.rank))
  }

let create = (~attrs=?, markType: markType) =>
  switch (attrs, markType.instance) {
  | (None, Some(instance)) => instance
  | _ => {
      markType,
      attrs: markType.attributes->Attributes.compute(attrs, ~owner=markType.name),
    }
  }

let toJson = ({markType, attrs}: mark): JSON.t => {
  let json = dict{"type": JSON.String(markType.name)}
  if !Attributes.isEmpty(attrs) {
    json->Dict.set("attrs", Object(attrs))
  }
  Object(json)
}

let attrsFromJson = json =>
  switch json {
  | Some(JSON.Object(attrs)) => Some(attrs)
  | _ => None
  }

let nameFromJson = json =>
  switch json->Dict.get("type") {
  | Some(JSON.String(name)) => name
  | _ => "undefined"
  }

let fromJson = (schema, json: option<JSON.t>) =>
  switch json {
  | Some(Object(json)) =>
    let name = nameFromJson(json)
    switch schema.markTypes->Map.get(name) {
    | Some(markType) => markType->create(~attrs=?attrsFromJson(json->Dict.get("attrs")))
    | None => Errors.range(`There is no mark type ${name} in this schema`)
    }
  | _ => Errors.range("Invalid input for Mark.fromJSON")
  }
