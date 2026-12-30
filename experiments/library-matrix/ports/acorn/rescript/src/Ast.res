// The ESTree node types, and the walk of the contract over them.

type position = {line: int, column: int}

type span = {
  start: int,
  stop: int,
  loc: option<(position, position)>,
  range: option<(int, int)>,
}

type literal =
  | Null
  | Bool(bool)
  | Number(float)
  | String(string)
  /** Its decimal digits. */
  | BigInt(string)
  | Regexp({
      pattern: string,
      flags: string,
      /** Whether the host's `RegExp` accepts the literal too. */
      isValid: bool,
    })

type rec node = {desc: desc, span: span}

and func = {
  id: option<node>,
  isGenerator: bool,
  isAsync: bool,
  hasExpressionBody: bool,
  params: array<node>,
  body: node,
}

and desc =
  // Statements
  | Program({sourceType: string, body: array<node>})
  | BlockStatement(array<node>)
  | StaticBlock(array<node>)
  | EmptyStatement
  | DebuggerStatement
  | ExpressionStatement({
      expression: node,
      /** The source text of a directive such as `"use strict"`, without its quotes. */
      directive: option<string>,
    })
  | IfStatement({test: node, consequent: node, alternate: option<node>})
  | LabeledStatement({label: node, body: node})
  | BreakStatement(option<node>)
  | ContinueStatement(option<node>)
  | WithStatement({obj: node, body: node})
  | SwitchStatement({discriminant: node, cases: array<node>})
  | SwitchCase({test: option<node>, consequent: array<node>})
  | ReturnStatement(option<node>)
  | ThrowStatement(node)
  | TryStatement({block: node, handler: option<node>, finalizer: option<node>})
  | CatchClause({param: option<node>, body: node})
  | WhileStatement({test: node, body: node})
  | DoWhileStatement({body: node, test: node})
  | ForStatement({init: option<node>, test: option<node>, update: option<node>, body: node})
  | ForInStatement({left: node, right: node, body: node})
  | ForOfStatement({isAwait: bool, left: node, right: node, body: node})
  | VariableDeclaration({
      /** `var`, `let`, `const`, `using` or `await using`. */
      kind: string,
      declarations: array<node>,
    })
  | VariableDeclarator({id: node, init: option<node>})
  // Functions and classes
  | FunctionDeclaration(func)
  | FunctionExpression(func)
  | ArrowFunctionExpression(func)
  | ClassDeclaration({id: option<node>, superClass: option<node>, body: node})
  | ClassExpression({id: option<node>, superClass: option<node>, body: node})
  | ClassBody(array<node>)
  | MethodDefinition({
      /** `constructor`, `method`, `get` or `set`. */
      kind: string,
      isStatic: bool,
      computed: bool,
      key: node,
      value: node,
    })
  | PropertyDefinition({isStatic: bool, computed: bool, key: node, value: option<node>})
  // Modules
  | ImportDeclaration({specifiers: array<node>, source: node, attributes: array<node>})
  | ImportSpecifier({imported: node, local: node})
  | ImportDefaultSpecifier(node)
  | ImportNamespaceSpecifier(node)
  | ImportAttribute({key: node, value: node})
  | ExportNamedDeclaration({
      declaration: option<node>,
      specifiers: array<node>,
      source: option<node>,
      attributes: array<node>,
    })
  | ExportSpecifier({local: node, exported: node})
  | ExportDefaultDeclaration(node)
  | ExportAllDeclaration({exported: option<node>, source: node, attributes: array<node>})
  // Expressions
  | Identifier(string)
  | PrivateIdentifier(string)
  | Literal({value: literal, raw: string})
  | ThisExpression
  | Super
  | ArrayExpression(array<option<node>>)
  | ObjectExpression(array<node>)
  | Property({
      /** `init`, `get` or `set`. */
      kind: string,
      isMethod: bool,
      shorthand: bool,
      computed: bool,
      key: node,
      value: node,
    })
  | TemplateLiteral({quasis: array<node>, expressions: array<node>})
  | TemplateElement({
      raw: string,
      /** None if an escape in the element is malformed. */
      cooked: option<string>,
      isTail: bool,
    })
  | TaggedTemplateExpression({tag: node, quasi: node})
  | MemberExpression({obj: node, property: node, computed: bool, optional: bool})
  | CallExpression({callee: node, args: array<node>, optional: bool})
  | NewExpression({callee: node, args: array<node>})
  | ChainExpression(node)
  | UnaryExpression({operator: string, argument: node})
  | UpdateExpression({operator: string, prefix: bool, argument: node})
  | BinaryExpression({operator: string, left: node, right: node})
  | LogicalExpression({operator: string, left: node, right: node})
  | AssignmentExpression({operator: string, left: node, right: node})
  | ConditionalExpression({test: node, consequent: node, alternate: node})
  | SequenceExpression(array<node>)
  | SpreadElement(node)
  | YieldExpression({delegate: bool, argument: option<node>})
  | AwaitExpression(node)
  | ImportExpression({source: node, options: option<node>})
  | MetaProperty({meta: node, property: node})
  // Patterns
  | ArrayPattern(array<option<node>>)
  | ObjectPattern(array<node>)
  | RestElement(node)
  | AssignmentPattern({left: node, right: node})

type comment = {isBlock: bool, text: string, span: span}

// The names of the node types in the order of their ordinals.
let typeNames = [
  "ArrayExpression",
  "ArrayPattern",
  "ArrowFunctionExpression",
  "AssignmentExpression",
  "AssignmentPattern",
  "AwaitExpression",
  "BinaryExpression",
  "BlockStatement",
  "BreakStatement",
  "CallExpression",
  "CatchClause",
  "ChainExpression",
  "ClassBody",
  "ClassDeclaration",
  "ClassExpression",
  "ConditionalExpression",
  "ContinueStatement",
  "DebuggerStatement",
  "DoWhileStatement",
  "EmptyStatement",
  "ExportAllDeclaration",
  "ExportDefaultDeclaration",
  "ExportNamedDeclaration",
  "ExportSpecifier",
  "ExpressionStatement",
  "ForInStatement",
  "ForOfStatement",
  "ForStatement",
  "FunctionDeclaration",
  "FunctionExpression",
  "Identifier",
  "IfStatement",
  "ImportAttribute",
  "ImportDeclaration",
  "ImportDefaultSpecifier",
  "ImportExpression",
  "ImportNamespaceSpecifier",
  "ImportSpecifier",
  "LabeledStatement",
  "Literal",
  "LogicalExpression",
  "MemberExpression",
  "MetaProperty",
  "MethodDefinition",
  "NewExpression",
  "ObjectExpression",
  "ObjectPattern",
  "PrivateIdentifier",
  "Program",
  "Property",
  "PropertyDefinition",
  "RestElement",
  "ReturnStatement",
  "SequenceExpression",
  "SpreadElement",
  "StaticBlock",
  "Super",
  "SwitchCase",
  "SwitchStatement",
  "TaggedTemplateExpression",
  "TemplateElement",
  "TemplateLiteral",
  "ThisExpression",
  "ThrowStatement",
  "TryStatement",
  "UnaryExpression",
  "UpdateExpression",
  "VariableDeclaration",
  "VariableDeclarator",
  "WhileStatement",
  "WithStatement",
  "YieldExpression",
]

let ordinal = x =>
  switch x {
  | ArrayExpression(_) => 0
  | ArrayPattern(_) => 1
  | ArrowFunctionExpression(_) => 2
  | AssignmentExpression(_) => 3
  | AssignmentPattern(_) => 4
  | AwaitExpression(_) => 5
  | BinaryExpression(_) => 6
  | BlockStatement(_) => 7
  | BreakStatement(_) => 8
  | CallExpression(_) => 9
  | CatchClause(_) => 10
  | ChainExpression(_) => 11
  | ClassBody(_) => 12
  | ClassDeclaration(_) => 13
  | ClassExpression(_) => 14
  | ConditionalExpression(_) => 15
  | ContinueStatement(_) => 16
  | DebuggerStatement => 17
  | DoWhileStatement(_) => 18
  | EmptyStatement => 19
  | ExportAllDeclaration(_) => 20
  | ExportDefaultDeclaration(_) => 21
  | ExportNamedDeclaration(_) => 22
  | ExportSpecifier(_) => 23
  | ExpressionStatement(_) => 24
  | ForInStatement(_) => 25
  | ForOfStatement(_) => 26
  | ForStatement(_) => 27
  | FunctionDeclaration(_) => 28
  | FunctionExpression(_) => 29
  | Identifier(_) => 30
  | IfStatement(_) => 31
  | ImportAttribute(_) => 32
  | ImportDeclaration(_) => 33
  | ImportDefaultSpecifier(_) => 34
  | ImportExpression(_) => 35
  | ImportNamespaceSpecifier(_) => 36
  | ImportSpecifier(_) => 37
  | LabeledStatement(_) => 38
  | Literal(_) => 39
  | LogicalExpression(_) => 40
  | MemberExpression(_) => 41
  | MetaProperty(_) => 42
  | MethodDefinition(_) => 43
  | NewExpression(_) => 44
  | ObjectExpression(_) => 45
  | ObjectPattern(_) => 46
  | PrivateIdentifier(_) => 47
  | Program(_) => 48
  | Property(_) => 49
  | PropertyDefinition(_) => 50
  | RestElement(_) => 51
  | ReturnStatement(_) => 52
  | SequenceExpression(_) => 53
  | SpreadElement(_) => 54
  | StaticBlock(_) => 55
  | Super => 56
  | SwitchCase(_) => 57
  | SwitchStatement(_) => 58
  | TaggedTemplateExpression(_) => 59
  | TemplateElement(_) => 60
  | TemplateLiteral(_) => 61
  | ThisExpression => 62
  | ThrowStatement(_) => 63
  | TryStatement(_) => 64
  | UnaryExpression(_) => 65
  | UpdateExpression(_) => 66
  | VariableDeclaration(_) => 67
  | VariableDeclarator(_) => 68
  | WhileStatement(_) => 69
  | WithStatement(_) => 70
  | YieldExpression(_) => 71
  }

// What the walk reports the fields of a node to.
type sink = {
  text: (string, string) => unit,
  optionalText: (string, option<string>) => unit,
  flag: (string, bool) => unit,
  child: (string, node) => unit,
  optionalChild: (string, option<node>) => unit,
  list: (string, array<node>) => unit,
  optionalList: (string, array<option<node>>) => unit,
  literal: literal => unit,
}

let funcFields = (sink, f) => {
  sink.optionalChild("id", f.id)
  sink.flag("generator", f.isGenerator)
  sink.flag("async", f.isAsync)
  sink.flag("expression", f.hasExpressionBody)
  sink.list("params", f.params)
  sink.child("body", f.body)
}

let fields = (sink, x) =>
  switch x {
  | FunctionDeclaration(f) | FunctionExpression(f) | ArrowFunctionExpression(f) =>
    funcFields(sink, f)
  | DebuggerStatement | EmptyStatement | Super | ThisExpression => ()
  | Program({sourceType, body}) =>
    sink.text("sourceType", sourceType)
    sink.list("body", body)
  | BlockStatement(body) => sink.list("body", body)
  | StaticBlock(body) => sink.list("body", body)
  | ExpressionStatement({expression, directive}) =>
    sink.child("expression", expression)
    sink.optionalText("directive", directive)
  | IfStatement({test, consequent, alternate}) =>
    sink.child("test", test)
    sink.child("consequent", consequent)
    sink.optionalChild("alternate", alternate)
  | LabeledStatement({label, body}) =>
    sink.child("label", label)
    sink.child("body", body)
  | BreakStatement(label) => sink.optionalChild("label", label)
  | ContinueStatement(label) => sink.optionalChild("label", label)
  | WithStatement({obj, body}) =>
    sink.child("object", obj)
    sink.child("body", body)
  | SwitchStatement({discriminant, cases}) =>
    sink.child("discriminant", discriminant)
    sink.list("cases", cases)
  | SwitchCase({test, consequent}) =>
    sink.optionalChild("test", test)
    sink.list("consequent", consequent)
  | ReturnStatement(argument) => sink.optionalChild("argument", argument)
  | ThrowStatement(argument) => sink.child("argument", argument)
  | TryStatement({block, handler, finalizer}) =>
    sink.child("block", block)
    sink.optionalChild("handler", handler)
    sink.optionalChild("finalizer", finalizer)
  | CatchClause({param, body}) =>
    sink.optionalChild("param", param)
    sink.child("body", body)
  | WhileStatement({test, body}) =>
    sink.child("test", test)
    sink.child("body", body)
  | DoWhileStatement({body, test}) =>
    sink.child("body", body)
    sink.child("test", test)
  | ForStatement({init, test, update, body}) =>
    sink.optionalChild("init", init)
    sink.optionalChild("test", test)
    sink.optionalChild("update", update)
    sink.child("body", body)
  | ForInStatement({left, right, body}) =>
    sink.child("left", left)
    sink.child("right", right)
    sink.child("body", body)
  | ForOfStatement({isAwait, left, right, body}) =>
    sink.flag("await", isAwait)
    sink.child("left", left)
    sink.child("right", right)
    sink.child("body", body)
  | VariableDeclaration({kind, declarations}) =>
    sink.text("kind", kind)
    sink.list("declarations", declarations)
  | VariableDeclarator({id, init}) =>
    sink.child("id", id)
    sink.optionalChild("init", init)
  | ClassDeclaration({id, superClass, body}) =>
    sink.optionalChild("id", id)
    sink.optionalChild("superClass", superClass)
    sink.child("body", body)
  | ClassExpression({id, superClass, body}) =>
    sink.optionalChild("id", id)
    sink.optionalChild("superClass", superClass)
    sink.child("body", body)
  | ClassBody(body) => sink.list("body", body)
  | MethodDefinition({kind, isStatic, computed, key, value}) =>
    sink.text("kind", kind)
    sink.flag("static", isStatic)
    sink.flag("computed", computed)
    sink.child("key", key)
    sink.child("value", value)
  | PropertyDefinition({isStatic, computed, key, value}) =>
    sink.flag("static", isStatic)
    sink.flag("computed", computed)
    sink.child("key", key)
    sink.optionalChild("value", value)
  | ImportDeclaration({specifiers, source, attributes}) =>
    sink.list("specifiers", specifiers)
    sink.child("source", source)
    sink.list("attributes", attributes)
  | ImportSpecifier({imported, local}) =>
    sink.child("imported", imported)
    sink.child("local", local)
  | ImportDefaultSpecifier(local) => sink.child("local", local)
  | ImportNamespaceSpecifier(local) => sink.child("local", local)
  | ImportAttribute({key, value}) =>
    sink.child("key", key)
    sink.child("value", value)
  | ExportNamedDeclaration({declaration, specifiers, source, attributes}) =>
    sink.optionalChild("declaration", declaration)
    sink.list("specifiers", specifiers)
    sink.optionalChild("source", source)
    sink.list("attributes", attributes)
  | ExportSpecifier({local, exported}) =>
    sink.child("local", local)
    sink.child("exported", exported)
  | ExportDefaultDeclaration(declaration) => sink.child("declaration", declaration)
  | ExportAllDeclaration({exported, source, attributes}) =>
    sink.optionalChild("exported", exported)
    sink.child("source", source)
    sink.list("attributes", attributes)
  | Identifier(name) => sink.text("name", name)
  | PrivateIdentifier(name) => sink.text("name", name)
  | Literal({value, raw}) =>
    sink.literal(value)
    sink.text("raw", raw)
  | ArrayExpression(elements) => sink.optionalList("elements", elements)
  | ObjectExpression(properties) => sink.list("properties", properties)
  | Property({kind, isMethod, shorthand, computed, key, value}) =>
    sink.text("kind", kind)
    sink.flag("method", isMethod)
    sink.flag("shorthand", shorthand)
    sink.flag("computed", computed)
    sink.child("key", key)
    sink.child("value", value)
  | TemplateLiteral({quasis, expressions}) =>
    sink.list("quasis", quasis)
    sink.list("expressions", expressions)
  | TemplateElement({raw, cooked, isTail}) =>
    sink.text("raw", raw)
    sink.optionalText("cooked", cooked)
    sink.flag("tail", isTail)
  | TaggedTemplateExpression({tag, quasi}) =>
    sink.child("tag", tag)
    sink.child("quasi", quasi)
  | MemberExpression({obj, property, computed, optional}) =>
    sink.child("object", obj)
    sink.child("property", property)
    sink.flag("computed", computed)
    sink.flag("optional", optional)
  | CallExpression({callee, args, optional}) =>
    sink.child("callee", callee)
    sink.list("arguments", args)
    sink.flag("optional", optional)
  | NewExpression({callee, args}) =>
    sink.child("callee", callee)
    sink.list("arguments", args)
  | ChainExpression(expression) => sink.child("expression", expression)
  | UnaryExpression({operator, argument}) =>
    sink.text("operator", operator)
    sink.flag("prefix", true)
    sink.child("argument", argument)
  | UpdateExpression({operator, prefix, argument}) =>
    sink.text("operator", operator)
    sink.flag("prefix", prefix)
    sink.child("argument", argument)
  | BinaryExpression({operator, left, right}) =>
    sink.text("operator", operator)
    sink.child("left", left)
    sink.child("right", right)
  | LogicalExpression({operator, left, right}) =>
    sink.text("operator", operator)
    sink.child("left", left)
    sink.child("right", right)
  | AssignmentExpression({operator, left, right}) =>
    sink.text("operator", operator)
    sink.child("left", left)
    sink.child("right", right)
  | ConditionalExpression({test, consequent, alternate}) =>
    sink.child("test", test)
    sink.child("consequent", consequent)
    sink.child("alternate", alternate)
  | SequenceExpression(expressions) => sink.list("expressions", expressions)
  | SpreadElement(argument) => sink.child("argument", argument)
  | YieldExpression({delegate, argument}) =>
    sink.flag("delegate", delegate)
    sink.optionalChild("argument", argument)
  | AwaitExpression(argument) => sink.child("argument", argument)
  | ImportExpression({source, options}) =>
    sink.child("source", source)
    sink.optionalChild("options", options)
  | MetaProperty({meta, property}) =>
    sink.child("meta", meta)
    sink.child("property", property)
  | ArrayPattern(elements) => sink.optionalList("elements", elements)
  | ObjectPattern(properties) => sink.list("properties", properties)
  | RestElement(argument) => sink.child("argument", argument)
  | AssignmentPattern({left, right}) =>
    sink.child("left", left)
    sink.child("right", right)
  }
