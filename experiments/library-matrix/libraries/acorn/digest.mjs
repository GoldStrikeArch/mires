// The digest walk of CONTRACT.md: `fields` lists every node type's fields once, in contract order,
// and reports them to a sink. `Digest` folds them into counts and a hash; `Tree` builds ESTree JSON.

export const NODE_TYPES = [
  'ArrayExpression', 'ArrayPattern', 'ArrowFunctionExpression', 'AssignmentExpression', 'AssignmentPattern', 'AwaitExpression',
  'BinaryExpression', 'BlockStatement', 'BreakStatement', 'CallExpression', 'CatchClause', 'ChainExpression', 'ClassBody',
  'ClassDeclaration', 'ClassExpression', 'ConditionalExpression', 'ContinueStatement', 'DebuggerStatement', 'DoWhileStatement',
  'EmptyStatement', 'ExportAllDeclaration', 'ExportDefaultDeclaration', 'ExportNamedDeclaration', 'ExportSpecifier',
  'ExpressionStatement', 'ForInStatement', 'ForOfStatement', 'ForStatement', 'FunctionDeclaration', 'FunctionExpression',
  'Identifier', 'IfStatement', 'ImportAttribute', 'ImportDeclaration', 'ImportDefaultSpecifier', 'ImportExpression',
  'ImportNamespaceSpecifier', 'ImportSpecifier', 'LabeledStatement', 'Literal', 'LogicalExpression', 'MemberExpression',
  'MetaProperty', 'MethodDefinition', 'NewExpression', 'ObjectExpression', 'ObjectPattern', 'PrivateIdentifier', 'Program',
  'Property', 'PropertyDefinition', 'RestElement', 'ReturnStatement', 'SequenceExpression', 'SpreadElement', 'StaticBlock',
  'Super', 'SwitchCase', 'SwitchStatement', 'TaggedTemplateExpression', 'TemplateElement', 'TemplateLiteral', 'ThisExpression',
  'ThrowStatement', 'TryStatement', 'UnaryExpression', 'UpdateExpression', 'VariableDeclaration', 'VariableDeclarator',
  'WhileStatement', 'WithStatement', 'YieldExpression',
]

const ORDINAL = new Map(NODE_TYPES.map((type, index) => [type, index]))

// Fields an older ecmaVersion leaves off a node are reported as their default: false, null or [].
function fields(node, sink) {
  switch (node.type) {
    case 'Program':
      sink.text('sourceType', node.sourceType)
      sink.list('body', node.body)
      break
    case 'BlockStatement':
    case 'ClassBody':
    case 'StaticBlock':
      sink.list('body', node.body)
      break
    case 'EmptyStatement':
    case 'DebuggerStatement':
    case 'ThisExpression':
    case 'Super':
      break
    case 'ExpressionStatement':
      sink.child('expression', node.expression)
      sink.optionalText('directive', node.directive ?? null)
      break
    case 'ChainExpression':
      sink.child('expression', node.expression)
      break
    case 'IfStatement':
    case 'ConditionalExpression':
      sink.child('test', node.test)
      sink.child('consequent', node.consequent)
      sink.child('alternate', node.alternate)
      break
    case 'LabeledStatement':
      sink.child('label', node.label)
      sink.child('body', node.body)
      break
    case 'BreakStatement':
    case 'ContinueStatement':
      sink.child('label', node.label)
      break
    case 'WithStatement':
      sink.child('object', node.object)
      sink.child('body', node.body)
      break
    case 'SwitchStatement':
      sink.child('discriminant', node.discriminant)
      sink.list('cases', node.cases)
      break
    case 'SwitchCase':
      sink.child('test', node.test)
      sink.list('consequent', node.consequent)
      break
    case 'ReturnStatement':
    case 'ThrowStatement':
    case 'SpreadElement':
    case 'RestElement':
    case 'AwaitExpression':
      sink.child('argument', node.argument)
      break
    case 'TryStatement':
      sink.child('block', node.block)
      sink.child('handler', node.handler)
      sink.child('finalizer', node.finalizer)
      break
    case 'CatchClause':
      sink.child('param', node.param)
      sink.child('body', node.body)
      break
    case 'WhileStatement':
      sink.child('test', node.test)
      sink.child('body', node.body)
      break
    case 'DoWhileStatement':
      sink.child('body', node.body)
      sink.child('test', node.test)
      break
    case 'ForStatement':
      sink.child('init', node.init)
      sink.child('test', node.test)
      sink.child('update', node.update)
      sink.child('body', node.body)
      break
    case 'ForInStatement':
      sink.child('left', node.left)
      sink.child('right', node.right)
      sink.child('body', node.body)
      break
    case 'ForOfStatement':
      sink.flag('await', node.await === true)
      sink.child('left', node.left)
      sink.child('right', node.right)
      sink.child('body', node.body)
      break
    case 'FunctionDeclaration':
    case 'FunctionExpression':
    case 'ArrowFunctionExpression':
      sink.child('id', node.id)
      sink.flag('generator', node.generator === true)
      sink.flag('async', node.async === true)
      sink.flag('expression', node.expression === true)
      sink.list('params', node.params)
      sink.child('body', node.body)
      break
    case 'VariableDeclaration':
      sink.text('kind', node.kind)
      sink.list('declarations', node.declarations)
      break
    case 'VariableDeclarator':
      sink.child('id', node.id)
      sink.child('init', node.init)
      break
    case 'ClassDeclaration':
    case 'ClassExpression':
      sink.child('id', node.id)
      sink.child('superClass', node.superClass)
      sink.child('body', node.body)
      break
    case 'MethodDefinition':
      sink.text('kind', node.kind)
      sink.flag('static', node.static)
      sink.flag('computed', node.computed)
      sink.child('key', node.key)
      sink.child('value', node.value)
      break
    case 'PropertyDefinition':
      sink.flag('static', node.static)
      sink.flag('computed', node.computed)
      sink.child('key', node.key)
      sink.child('value', node.value)
      break
    case 'ImportDeclaration':
      sink.list('specifiers', node.specifiers)
      sink.child('source', node.source)
      sink.list('attributes', node.attributes ?? [])
      break
    case 'ImportSpecifier':
      sink.child('imported', node.imported)
      sink.child('local', node.local)
      break
    case 'ImportDefaultSpecifier':
    case 'ImportNamespaceSpecifier':
      sink.child('local', node.local)
      break
    case 'ImportAttribute':
      sink.child('key', node.key)
      sink.child('value', node.value)
      break
    case 'ExportNamedDeclaration':
      sink.child('declaration', node.declaration)
      sink.list('specifiers', node.specifiers)
      sink.child('source', node.source)
      sink.list('attributes', node.attributes ?? [])
      break
    case 'ExportSpecifier':
      sink.child('local', node.local)
      sink.child('exported', node.exported)
      break
    case 'ExportDefaultDeclaration':
      sink.child('declaration', node.declaration)
      break
    case 'ExportAllDeclaration':
      sink.child('exported', node.exported ?? null)
      sink.child('source', node.source)
      sink.list('attributes', node.attributes ?? [])
      break
    case 'Identifier':
    case 'PrivateIdentifier':
      sink.text('name', node.name)
      break
    case 'Literal':
      literal(node, sink)
      break
    case 'ArrayExpression':
    case 'ArrayPattern':
      sink.list('elements', node.elements)
      break
    case 'ObjectExpression':
    case 'ObjectPattern':
      sink.list('properties', node.properties)
      break
    case 'Property':
      sink.text('kind', node.kind)
      sink.flag('method', node.method === true)
      sink.flag('shorthand', node.shorthand === true)
      sink.flag('computed', node.computed === true)
      sink.child('key', node.key)
      sink.child('value', node.value)
      break
    case 'TemplateLiteral':
      sink.list('quasis', node.quasis)
      sink.list('expressions', node.expressions)
      break
    case 'TemplateElement':
      sink.text('raw', node.value.raw)
      sink.optionalText('cooked', node.value.cooked)
      sink.flag('tail', node.tail)
      break
    case 'TaggedTemplateExpression':
      sink.child('tag', node.tag)
      sink.child('quasi', node.quasi)
      break
    case 'MemberExpression':
      sink.child('object', node.object)
      sink.child('property', node.property)
      sink.flag('computed', node.computed)
      sink.flag('optional', node.optional === true)
      break
    case 'CallExpression':
      sink.child('callee', node.callee)
      sink.list('arguments', node.arguments)
      sink.flag('optional', node.optional === true)
      break
    case 'NewExpression':
      sink.child('callee', node.callee)
      sink.list('arguments', node.arguments)
      break
    case 'UnaryExpression':
    case 'UpdateExpression':
      sink.text('operator', node.operator)
      sink.flag('prefix', node.prefix)
      sink.child('argument', node.argument)
      break
    case 'BinaryExpression':
    case 'LogicalExpression':
    case 'AssignmentExpression':
      sink.text('operator', node.operator)
      sink.child('left', node.left)
      sink.child('right', node.right)
      break
    case 'AssignmentPattern':
      sink.child('left', node.left)
      sink.child('right', node.right)
      break
    case 'SequenceExpression':
      sink.list('expressions', node.expressions)
      break
    case 'YieldExpression':
      sink.flag('delegate', node.delegate)
      sink.child('argument', node.argument)
      break
    case 'ImportExpression':
      sink.child('source', node.source)
      sink.child('options', node.options ?? null)
      break
    case 'MetaProperty':
      sink.child('meta', node.meta)
      sink.child('property', node.property)
      break
    default:
      throw new Error(`no fields for ${node.type}`)
  }
}

function literal(node, sink) {
  const { value } = node
  if (node.regex) sink.regexp(node.regex.pattern, node.regex.flags, value !== null)
  else if (node.bigint !== undefined) sink.bigint(node.bigint)
  else if (value === null) sink.nullValue()
  else if (typeof value === 'number') sink.number(value)
  else if (typeof value === 'boolean') sink.boolean(value)
  else sink.string(value)
  sink.text('raw', node.raw)
}

const PRIME = 0x01000193
const TWO_32 = 2 ** 32
const TWO_53 = 2 ** 53

export class Digest {
  constructor() {
    this.hash = 0x811c9dc5 | 0
    this.nodes = 0
    this.counts = NODE_TYPES.map(() => 0)
  }

  mix(value) {
    this.hash = Math.imul(this.hash ^ value, PRIME)
  }

  units(text) {
    for (let index = 0; index < text.length; index++) this.mix(text.charCodeAt(index))
    this.mix(text.length + 1)
  }

  text(_name, text) {
    this.units(text)
  }

  optionalText(_name, text) {
    if (text === null) this.mix(0)
    else this.units(text)
  }

  flag(_name, value) {
    this.mix(value ? 1 : 0)
  }

  span(node) {
    this.mix(node.start)
    this.mix(node.end)
    if (node.loc) {
      this.mix(node.loc.start.line)
      this.mix(node.loc.start.column)
      this.mix(node.loc.end.line)
      this.mix(node.loc.end.column)
    }
    if (node.range) {
      this.mix(node.range[0])
      this.mix(node.range[1])
    }
  }

  child(_name, node) {
    if (node === null) {
      this.mix(0)
      return
    }
    const ordinal = ORDINAL.get(node.type)
    this.nodes++
    this.counts[ordinal]++
    this.mix(ordinal + 1)
    this.span(node)
    fields(node, this)
  }

  list(name, nodes) {
    this.mix(nodes.length)
    for (const node of nodes) this.child(name, node)
  }

  comment(comment) {
    this.flag('block', comment.type === 'Block')
    this.span(comment)
    this.units(comment.value)
  }

  nullValue() {
    this.mix(0)
  }

  boolean(value) {
    this.mix(1)
    this.flag('value', value)
  }

  // Exact for every double a literal can have: a power-of-two scale, then 32-bit pieces.
  number(value) {
    this.mix(2)
    if (value === Infinity) {
      this.mix(-1)
      return
    }
    let scaled = value
    let scale = 0
    while (scaled >= TWO_53) {
      scaled /= TWO_32
      scale++
    }
    while (scaled !== 0 && scaled < 1) {
      scaled *= TWO_32
      scale--
    }
    const whole = Math.floor(scaled)
    this.mix(scale)
    this.mix(Math.floor(whole / TWO_32))
    this.mix(whole % TWO_32)
    if (scaled !== whole) {
      const high = (scaled - whole) * TWO_32
      this.mix(Math.floor(high))
      this.mix((high - Math.floor(high)) * TWO_32)
    }
  }

  string(value) {
    this.mix(3)
    this.units(value)
  }

  bigint(digits) {
    this.mix(4)
    this.units(digits)
  }

  regexp(pattern, flags, instantiated) {
    this.mix(5)
    this.units(pattern)
    this.units(flags)
    this.flag('value', instantiated)
  }

  types() {
    const types = {}
    NODE_TYPES.forEach((type, ordinal) => {
      if (this.counts[ordinal] > 0) types[type] = this.counts[ordinal]
    })
    return types
  }
}

export class Tree {
  constructor(type, node) {
    this.json = { type, start: node.start, end: node.end }
    if (node.loc) {
      const { start, end } = node.loc
      this.json.loc = { start: { line: start.line, column: start.column }, end: { line: end.line, column: end.column } }
    }
    if (node.range) this.json.range = [node.range[0], node.range[1]]
  }

  static of(node) {
    if (node === null) return null
    const tree = new Tree(node.type, node)
    fields(node, tree)
    return tree.json
  }

  static comment(comment) {
    const tree = new Tree(comment.type, comment)
    tree.text('value', comment.value)
    return tree.json
  }

  text(name, text) {
    this.json[name] = text
  }

  optionalText(name, text) {
    this.json[name] = text
  }

  flag(name, value) {
    this.json[name] = value
  }

  child(name, node) {
    this.json[name] = Tree.of(node)
  }

  list(name, nodes) {
    this.json[name] = nodes.map(Tree.of)
  }

  nullValue() {
    this.json.value = null
  }

  boolean(value) {
    this.json.value = value
  }

  number(value) {
    this.json.value = value
  }

  string(value) {
    this.json.value = value
  }

  // JSON has no BigInt: ESTree puts null in `value` and the decimal digits in `bigint`.
  bigint(digits) {
    this.json.value = null
    this.json.bigint = digits
  }

  regexp(pattern, flags, instantiated) {
    this.json.value = instantiated ? {} : null
    this.json.regex = { pattern, flags }
  }
}
