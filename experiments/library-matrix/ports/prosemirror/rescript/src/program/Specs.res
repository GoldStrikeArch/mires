// The schema of the program: basic blocks, lists, tables and marks.

let number = (default): Spec.attribute => {default: JSON.Number(default), validate: "number"}
let string: Spec.attribute = {validate: "string"}
let optionalString: Spec.attribute = {default: JSON.Null, validate: "string|null"}

let nodes: dict<Spec.node> = dict{
  "doc": {content: "block+", attrs: dict{"version": number(0.)}},
  "paragraph": {content: "inline*", group: "block"},
  "blockquote": {content: "block+", group: "block", defining: true},
  "horizontal_rule": {group: "block"},
  "heading": {
    content: "(text | image)*",
    group: "block",
    attrs: dict{"level": number(1.)},
    defining: true,
  },
  "code_block": {content: "text*", marks: "", group: "block", code: true, defining: true},
  "text": {group: "inline"},
  "image": {inline: true, group: "inline", attrs: dict{"src": string, "alt": optionalString}},
  "hard_break": {inline: true, group: "inline", linebreakReplacement: true},
  "ordered_list": {content: "list_item+", group: "block", attrs: dict{"order": number(1.)}},
  "bullet_list": {content: "list_item+", group: "block"},
  "list_item": {content: "paragraph block*", defining: true},
  "table": {content: "table_row+", group: "block", isolating: true},
  "table_row": {content: "table_cell{2,3}"},
  "table_cell": {content: "block+", isolating: true},
}

let marks: dict<Spec.mark> = dict{
  "link": {attrs: dict{"href": string, "title": optionalString}, inclusive: false},
  "em": {group: "format"},
  "strong": {group: "format"},
  "code": {excludes: "code format"},
  "comment": {attrs: dict{"id": {validate: "number"}}, excludes: "", inclusive: false},
}
