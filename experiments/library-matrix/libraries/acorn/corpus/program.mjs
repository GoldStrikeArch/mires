// A seeded generator of large valid programs shaped like a bundler's output: a module table whose
// factories hold classes, functions, control flow, patterns, templates, regular expressions and
// comments. The same seed and size always give the same text.

const WORDS = ('render update commit schedule resolve normalize element fiber context buffer cursor pointer session channel ' +
  'request response payload segment matrix vector layout viewport selection transaction snapshot registry observer listener ' +
  'handler factory adapter provider consumer reducer selector iterator generator accumulator descriptor').split(' ')
const REGEXPS = [
  '/^(?:\\/(?:[^\\n\\r\\/[\\\\]|\\\\.|\\[(?:[^\\]\\\\]|\\\\.)*\\])+\\/)[dgimsuvy]*$/', '/\\s+|\\/\\*[^]*?\\*\\//g', '/[\\u00a0-\\uffff]/',
  '/(?<year>\\d{4})-(?<month>\\d{2})-(?<day>\\d{2})/u', '/\\p{ID_Start}[$\\p{ID_Continue}\\u200c\\u200d]*/gu', '/[\\p{L}--[a-z]]/v',
  '/(["\'])(?:(?!\\1)[^\\\\\\n]|\\\\.)*\\1/y', '/^-?(?:0|[1-9]\\d*)(?:\\.\\d+)?(?:[eE][+-]?\\d+)?$/', '/<(\\w+)[^>]*>(?:.*?)<\\/\\1>/is', '/(?<=\\$)\\d{1,3}(?:,\\d{3})*(?!\\d)/',
]
const BINARY = ['+', '-', '*', '/', '%', '**', '==', '!=', '===', '!==', '<', '>', '<=', '>=', '<<', '>>', '>>>', '&', '|', '^', 'instanceof', 'in']
const ASSIGN = ['=', '+=', '-=', '*=', '||=', '&&=', '??=', '|=', '<<=', '>>>=']
const STRINGS = ['"use the %s"', "'\\u{1F600} ok\\n'", '"it\\\'s \\x41\\t"', "'naïve café'", '"変数 %s"', "'line \\\ncontinued'", '"\\ud83d\\ude80 done"']

function mulberry32(seed) {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let mixed = Math.imul(state ^ (state >>> 15), state | 1)
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61)
    return (mixed ^ (mixed >>> 14)) >>> 0
  }
}

class Program {
  constructor(seed) {
    this.next = mulberry32(seed)
    this.serial = 0
    this.scopes = [['require', 'exports', 'moduleRecord']]
    this.async = false
    this.generator = false
    this.privates = []
  }

  below(limit) {
    return this.next() % limit
  }

  chance(percent) {
    return this.below(100) < percent
  }

  pick(items) {
    return items[this.below(items.length)]
  }

  word() {
    const second = this.pick(WORDS)
    return this.pick(WORDS) + second[0].toUpperCase() + second.slice(1)
  }

  declare() {
    const name = `${this.word()}${this.chance(2) ? 'É' : ''}${++this.serial}`
    this.scopes[this.scopes.length - 1].push(name)
    return name
  }

  use() {
    const scope = this.scopes[this.scopes.length - 1 - this.below(Math.min(3, this.scopes.length))]
    return scope.length ? this.pick(scope) : 'globalThis'
  }

  scoped(body) {
    this.scopes.push([])
    const text = body()
    this.scopes.pop()
    return text
  }

  inFunction(async, generator, body) {
    const saved = [this.async, this.generator]
    this.async = async
    this.generator = generator
    const text = this.scoped(body)
    ;[this.async, this.generator] = saved
    return text
  }

  repeat(count, item, separator) {
    return Array.from({ length: count }, item).join(separator)
  }

  literal() {
    switch (this.below(9)) {
      case 0: return String(this.below(1000))
      case 1: return `0x${this.next().toString(16)}`
      case 2: return `${this.below(1000)}.${this.below(1000)}e-${this.below(20)}`
      case 3: return `${1 + this.below(999)}_${100 + this.below(900)}n`
      case 4: return this.pick(['true', 'false', 'null', 'this', 'void 0'])
      case 5: return this.pick(REGEXPS)
      default: return this.pick(STRINGS).replace('%s', this.word())
    }
  }

  params() {
    const list = []
    for (let count = this.below(4); count > 0; count--) list.push(this.chance(20) ? `${this.pattern(1)} = {}` : this.chance(15) ? `${this.declare()} = ${this.literal()}` : this.declare())
    if (this.chance(10)) list.push(`...${this.declare()}`)
    return list.join(', ')
  }

  pattern(depth) {
    if (this.chance(35)) return `[${this.declare()}, , ${depth > 0 ? this.pattern(depth - 1) : this.declare()} = [], ...${this.declare()}]`
    return `{ ${this.word()}: ${this.declare()}, ${depth > 0 ? `${this.word()}: ${this.pattern(depth - 1)}, ` : ''}${this.declare()} = ${this.literal()}, ...${this.declare()} }`
  }

  expression(depth) {
    if (depth <= 0) return this.chance(65) ? this.use() : this.literal()
    const next = () => this.expression(depth - 1)
    switch (this.below(22)) {
      case 0: case 1: case 2: return `${this.use()}.${this.word()}(${this.repeat(this.below(4), next, ', ')})`
      case 3: case 4: return `${this.use()}${this.pick(['.', '?.'])}${this.word()}[${next()}]`
      case 5: case 6: case 7: return `(${next()}) ${this.pick(BINARY)} (${next()})`
      case 8: return `${this.use()} && ${this.use()} || (${next()})`
      case 9: return `(${this.use()} ?? ${this.use()})`
      case 10: return `(${next()} ? ${next()} : ${next()})`
      case 11: return `{ ${this.properties(depth - 1)} }`.replace(/^/, '(').concat(')')
      case 12: return `[${this.repeat(this.below(5), next, ', ')}${this.chance(10) ? ', ...[]' : ''}]`.replace('[, ', '[')
      case 13: return `\`${this.word()} \${${next()}} – \${${this.use()}}\\n\``
      case 14: return `(${this.inFunction(this.async, false, () => `${this.async ? 'async ' : ''}(${this.params()}) => ${this.chance(50) ? this.block(depth - 1) : this.expression(0)}`)})`
      case 15: return `(${this.functionText('', depth - 1)})`
      case 16: return `new ${this.use()}(${next()})`
      case 17: return `${this.pick(['!', '-', 'typeof ', 'void ', '~'])}(${next()})`
      case 18: return this.async ? `(await ${this.use()}(${next()}))` : this.generator ? `(yield (${next()}))` : `${this.use()}++`
      case 19: return this.privates.length ? `(#${this.pick(this.privates)} in Object(${this.use()}))` : `delete ${this.use()}.${this.word()}`
      case 20: return `${this.use()}\`${this.word()}\${${next()}}\``
      default: return `(${this.use()}.${this.word()} ${this.pick(ASSIGN)} ${next()})`
    }
  }

  properties(depth) {
    return this.repeat(1 + this.below(5), () => {
      const key = `${this.word()}${++this.serial}`
      switch (this.below(8)) {
        case 0: return `"${key}": ${this.expression(depth)}`
        case 1: return `[${this.use()}]: ${this.expression(depth)}`
        case 2: return `get ${key}() ${this.inFunction(false, false, () => this.block(depth))}`
        case 3: return `async ${key}(${this.inFunction(true, false, () => `${this.params()}) ${this.block(depth)}`)}`
        case 4: return `...${this.use()}`
        case 5: return `${1 + this.below(99)}: ${this.expression(depth)}`
        default: return `${key}: ${this.expression(depth)}`
      }
    }, ', ')
  }

  functionText(name, depth) {
    const async = this.chance(20)
    const generator = this.chance(12)
    return this.inFunction(async, generator, () => `${async ? 'async ' : ''}function${generator ? '*' : ''} ${name}(${this.params()}) ${this.block(depth)}`)
  }

  classText(name, depth) {
    const privates = this.repeat(1 + this.below(3), () => `${this.word()}${++this.serial}`, ' ').split(' ')
    const outer = this.privates
    const derived = this.chance(40)
    const heritage = derived ? ` extends ${this.use()}` : ''
    this.privates = privates
    const members = [
      ...privates.map((field) => `#${field} = ${this.literal()};`),
      `constructor(${this.inFunction(false, false, () => `${this.declare()}) { ${derived ? 'super(); ' : ''}this.#${privates[0]} = ${this.use()} }`)}`,
      `static ${this.word()}${++this.serial} = ${this.inFunction(false, false, () => this.expression(1))};`,
      ...Array.from({ length: 1 + this.below(4) }, () => {
        const [prefix, async, generator] = this.pick([['', false, false], ['static ', false, false], ['async ', true, false], ['*', false, true], ['static async *', true, true]])
        return `${prefix}${this.word()}${++this.serial}(${this.inFunction(async, generator, () => `${this.params()}) ${this.block(depth)}`)}`
      }),
      `get ${this.word()}${++this.serial}() { return this.#${privates[0]} }`,
      ...(this.chance(20) ? [`static { ${this.use()}.${this.word()} = ${this.inFunction(false, false, () => this.expression(1))} }`] : []),
    ]
    this.privates = outer
    return `class ${name}${heritage} {\n${members.join('\n')}\n}`
  }

  block(depth) {
    return this.scoped(() => `{\n${this.repeat(1 + this.below(depth > 0 ? 5 : 2), () => this.statement(depth - 1), '\n')}\n}`)
  }

  comment() {
    return this.chance(70) ? `// ${this.word()} the ${this.word()} — ${this.word()}\n` : `/* ${this.word()}\n * ${this.word()} */ `
  }

  statement(depth) {
    const lead = this.chance(12) ? this.comment() : ''
    return lead + this.bareStatement(depth)
  }

  bareStatement(depth) {
    const end = this.chance(90) ? ';' : ''
    switch (depth < 0 ? this.below(5) : this.below(20)) {
      case 0: case 1: return `${this.pick(['var', 'let', 'const'])} ${this.initialised()}${end}`
      case 2: case 3: return `${this.use()}.${this.word()} ${this.pick(ASSIGN)} ${this.expression(2)};`
      case 4: return `${this.use()}.${this.word()}(${this.expression(1)});`
      case 5: return `const ${this.initialisedPattern()};`
      case 6: case 7: case 8: return `if (${this.expression(1)}) ${this.block(depth)}${this.chance(40) ? ` else ${this.block(depth)}` : ''}`
      case 9: return this.scoped(() => `for (let ${this.declare()} = (${this.expression(1)}); ${this.expression(1)}; ${this.use()}++) ${this.block(depth)}`)
      case 10: return this.scoped(() => `for (const ${this.chance(50) ? this.declare() : this.pattern(0)} of ${this.use()}) ${this.block(depth)}`)
      case 11: return `while (${this.expression(1)}) {\n${this.statement(depth - 1)}\n${this.pick(['break', 'continue'])} }`
      case 12: return `switch (${this.expression(1)}) { ${this.repeat(1 + this.below(4), () => `case ${this.literal()}: ${this.use()}.${this.word()}(); break;`, ' ')} default: ${this.use()}.${this.word()}() }`
      case 13: return `try ${this.block(depth)} ${this.scoped(() => `catch (${this.declare()}) ${this.block(depth)}`)}${this.chance(30) ? ` finally ${this.block(depth)}` : ''}`
      case 14: case 15: return this.functionText(this.declare(), depth)
      case 16: return this.classText(this.declare(), depth)
      case 17: return `throw new Error(${this.expression(1)});`
      case 18: { const label = `${this.word()}${++this.serial}`; return `${label}: for (var ${this.declare()} in ${this.use()}) { if (${this.use()}) break ${label}; }` }
      default: return `return ${this.expression(2)};`
    }
  }

  // The initialiser is generated first, so it cannot name the binding it initialises.
  initialised() {
    const value = this.expression(2)
    return `${this.declare()} = ${value}`
  }

  initialisedPattern() {
    const value = this.expression(1)
    return `${this.pattern(1)} = ${value}`
  }

  module(index) {
    return this.inFunction(false, false, () => {
      const strict = this.chance(50) ? '"use strict";\n' : ''
      return `"./src/${this.word()}/${index}.js": function (moduleRecord, exports, require) {\n${strict}${this.repeat(6 + this.below(12), () => this.statement(2), '\n')}\n}`
    })
  }
}

export function program(seed, units) {
  const generator = new Program(seed)
  const modules = []
  let length = 0
  while (length < units) {
    const text = generator.module(modules.length)
    modules.push(text)
    length += text.length
  }
  return `#!/usr/bin/env node\n(function (moduleTable) {\n"use strict";\nreturn moduleTable;\n})({\n${modules.join(',\n')}\n});\n`
}

const TOKEN = /[\p{ID_Start}$_#][\p{ID_Continue}$]*|\d[\w.]*|"(?:[^"\\\n]|\\[^])*"|\s+|[^]/gu

// `count` texts, each one `source` with a few random token edits: parse errors in many positions.
export function mutations(seed, source, count) {
  const random = new Program(seed)
  const tokens = source.match(TOKEN)
  return Array.from({ length: count }, () => {
    const copy = [...tokens]
    for (let edits = 1 + random.below(2); edits > 0; edits--) {
      const at = random.below(copy.length)
      switch (random.below(4)) {
        case 0: copy.splice(at, 1); break
        case 1: copy.splice(at, 0, random.pick(tokens)); break
        case 2: copy[at] = random.pick(tokens); break
        default: copy.splice(at, 0, random.pick(['(', ')', '{', '}', '[', ']', ';', ',', '=', '=>', '`', '/', '...', 'await', 'yield', 'let', '\n', 'async ', '🦀']))
      }
    }
    return copy.join('')
  })
}
