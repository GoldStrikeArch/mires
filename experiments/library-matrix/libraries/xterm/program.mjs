// The seeded program of terminal output that the reference, the restricted control and every port
// run. `open(options)` returns a core terminal.
const mulberry32 = (state) => () => {
  state = (state + 0x6d2b79f5) | 0
  let t = Math.imul(state ^ (state >>> 15), 1 | state)
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296
}
const mix = (h, v) => (Math.imul(h, 31) + v) | 0

const encode = (words) => words.map((word) => new TextEncoder().encode(word))
const WORDS = encode(['connection to the database closed by peer', 'retry after timeout', 'worker finished',
  'loading module from cache', 'request queue is empty', 'GET /api/v1/items?page=2 200 OK', 'POST /healthz 503',
  'index rebuilt for tenant', 'session expired', 'src/main.rs:42:17', 'compiling', 'warning: unused variable',
  'node_modules/.bin/esbuild --bundle', 'scheduler', 'the quick brown fox jumps over the lazy dog', 'ok',
  'transaction committed in 12 steps', 'flushing segment', 'downloading artifacts from the registry', 'done'])
const KEYS = encode(['id', 'user', 'latency', 'bytes', 'path', 'attempt', 'shard', 'trace'])
const LEVELS = [[36, 'DEBUG'], [32, 'INFO '], [32, 'INFO '], [32, 'INFO '], [33, 'WARN '], [31, 'ERROR']]
  .map(([color, name]) => ({ color, name: new TextEncoder().encode(name) }))
// CJK, astral emoji, joiners, variation selectors, flags, and combining marks of width 0.
const UNICODE = encode(['日本語', '端末', 'エミュレータ', '한국어', '中文字符', 'ｗｉｄｅ', '「引用」', '😀', '🚀',
  '👩‍💻', '❤️', '🇫🇷', '👍🏽', '𠀋𠮷', 'cafe\u0301', 'n\u0303andu\u0301', 'Z\u0351\u036b\u0343algo', 'สวัสดี',
  'हिन्दी', 'שָׁלוֹם', 'العربية', 'naïve', 'Grüße', 'żółw', 'привет', 'ελληνικά', '→', '✓', '░▒▓█', '│├─┤'])

// The generator writes bytes into one growing buffer, as a pty would.
class Output {
  bytes = new Uint8Array(65536)
  length = 0

  reserve(count) {
    if (this.length + count <= this.bytes.length) return
    const grown = new Uint8Array(this.bytes.length * 2)
    grown.set(this.bytes)
    this.bytes = grown
  }

  byte(value) {
    this.reserve(1)
    this.bytes[this.length++] = value
  }

  word(word) {
    this.reserve(word.length)
    const { bytes, length } = this
    for (let i = 0; i < word.length; i++) bytes[length + i] = word[i]
    this.length = length + word.length
  }

  ascii(text) {
    this.reserve(text.length)
    const { bytes, length } = this
    for (let i = 0; i < text.length; i++) bytes[length + i] = text.charCodeAt(i)
    this.length = length + text.length
  }

  number(value) {
    if (value >= 10) this.number(Math.floor(value / 10))
    this.byte(48 + (value % 10))
  }

  // CSI with one or two numbers and whatever follows them.
  csi(value, final) {
    this.ascii('\x1b[')
    this.number(value)
    this.ascii(final)
  }

  csi2(first, second, final) {
    this.ascii('\x1b[')
    this.number(first)
    this.byte(59)
    this.number(second)
    this.ascii(final)
  }

  drop(count) {
    this.bytes.copyWithin(0, count, this.length)
    this.length -= count
  }
}

// Realistic terminal output, one operation at a time.
class Generator {
  constructor(random, out) {
    this.random = random
    this.out = out
    this.fullScreen = false
  }

  below(limit) {
    return Math.floor(this.random() * limit)
  }

  pick(list) {
    return list[this.below(list.length)]
  }

  words(count) {
    for (let i = 0; i < count; i++) {
      if (i > 0) this.out.byte(32)
      this.out.word(this.pick(WORDS))
    }
  }

  // Leaves the alternate screen before anything that belongs to the shell.
  shell() {
    if (!this.fullScreen) return
    this.fullScreen = false
    this.out.ascii('\x1b[?25h\x1b[?1049l\x1b[23;0;0t\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?1l\x1b>')
  }

  // Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line.
  log() {
    const { out } = this
    this.shell()
    for (let line = 0; line < 8; line++) {
      out.ascii('\x1b[90m2026-01-')
      out.number(10 + this.below(20))
      out.byte(84)
      out.number(10 + this.below(14))
      out.byte(58)
      out.number(10 + this.below(50))
      out.ascii('Z\x1b[39m ')
      const level = this.pick(LEVELS)
      out.ascii('\x1b[1;')
      out.number(level.color)
      out.byte(109)
      out.word(level.name)
      out.ascii('\x1b[0m ')
      out.csi2(38, 5, ';')
      out.number(this.below(256))
      out.byte(109)
      out.word(this.pick(WORDS))
      out.ascii('\x1b[m ')
      this.words(1 + this.below(4))
      const extra = this.below(8)
      if (extra === 0) {
        out.ascii(' \x1b]8;id=')
        out.number(this.below(20))
        out.ascii(';https://example.test/')
        out.word(this.pick(WORDS))
        out.ascii('\x1b\\\x1b[4mopen\x1b[24m\x1b]8;;\x1b\\')
      } else if (extra === 1) {
        for (let done = 0; done < 3; done++) {
          out.ascii('\r\x1b[K\x1b[32m[')
          out.csi(1 + this.below(20), 'C')
          out.ascii('] ')
          out.number(this.below(100))
          out.ascii('%\x1b[0m')
        }
      } else {
        for (let pair = this.below(3); pair > 0; pair--) {
          out.ascii(' \x1b[3;38;2;')
          out.number(this.below(256))
          out.byte(59)
          out.number(this.below(256))
          out.byte(59)
          out.number(this.below(256))
          out.byte(109)
          out.word(this.pick(KEYS))
          out.ascii('\x1b[23;39m=')
          out.number(this.below(100000))
        }
      }
      out.ascii('\r\n')
    }
  }

  // One frame of a full-screen program: borders in the line-drawing charset, cursor addressing,
  // repeated characters, a scroll region, inserted and deleted lines and characters.
  frame(cols, rows) {
    const { out } = this
    if (!this.fullScreen) {
      this.fullScreen = true
      out.ascii('\x1b[?1049h\x1b[22;0;0t\x1b[?1h\x1b=\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b]2;')
      out.word(this.pick(WORDS))
      out.ascii(' - monitor\x07')
    }
    out.ascii('\x1b[?2026h\x1b[?25l\x1b[H\x1b[7m ')
    this.words(2)
    out.ascii('\x1b[K\x1b[0m\x1b[2;1H\x1b(0lq')
    out.csi(Math.max(cols - 3, 1), 'bk\x1b(B')
    for (let row = 3; row < rows - 1; row++) {
      out.csi2(row, 1, 'H\x1b(0x\x1b(B')
      out.csi2(38, 5, ';')
      out.number(this.below(256))
      out.byte(109)
      out.number(1000 + this.below(60000))
      out.ascii('\x1b[39m')
      out.csi(12, 'G')
      out.word(this.pick(WORDS))
      out.csi(4, 'X')
      out.csi(2 + this.below(6), 'C')
      out.csi2(48, 5, ';')
      out.number(16 + this.below(216))
      out.ascii('m ')
      out.csi(1 + this.below(12), 'b\x1b[49m ')
      this.words(1 + this.below(2))
      out.ascii('\x1b[K')
      out.csi2(row, cols, 'H\x1b(0x\x1b(B')
    }
    if (rows > 6) {
      out.csi2(4, rows - 2, 'r')
      out.csi2(rows - 2, 2, 'H\n')
      this.words(1)
      out.csi2(5, 3, 'H')
      out.csi(1 + this.below(2), 'M')
      out.csi(1 + this.below(2), 'L')
      this.words(1)
      out.ascii('\x1b[4;1H\x1bM\x1b[r')
    }
    out.csi2(Math.max(rows - 1, 1), 1, 'H\x1b7')
    this.words(1)
    out.ascii('\x1b8\x1b[4h> \x1b[4l')
    out.csi(1 + this.below(4), '@')
    out.csi(1 + this.below(4), 'P')
    out.csi2(rows, 1, 'H\x1b[48;2;')
    out.number(this.below(256))
    out.ascii(';40;80;97m\t')
    this.words(1)
    out.ascii('\x1b[K\x1b[m\x1b[?2026l')
  }

  // Three lines of mixed scripts with extended underline attributes.
  unicode() {
    const { out } = this
    this.shell()
    for (let line = 0; line < 3; line++) {
      const style = this.below(4)
      if (style === 0) {
        out.csi(4, ':3;58:5:')
        out.number(this.below(256))
        out.byte(109)
      } else if (style === 1) {
        out.ascii('\x1b[9;53;58:2::')
        out.number(this.below(256))
        out.ascii(':20:30m')
      }
      for (let count = 6 + this.below(20); count > 0; count--) {
        out.word(this.pick(UNICODE))
        if (this.below(3) > 0) out.byte(32)
      }
      out.ascii('\x1b[0m\r\n')
    }
  }

  // One logical line that wraps over many rows, plain or with wide characters.
  long() {
    const { out } = this
    this.shell()
    const wide = this.below(3) === 0
    for (let count = 10 + this.below(40); count > 0; count--) {
      out.word(wide && this.below(4) === 0 ? this.pick(UNICODE) : this.pick(WORDS))
      out.byte(32)
    }
    out.ascii('\r\n')
  }

  // Twenty random sequences from the whole supported set, malformed ones and invalid UTF-8
  // included. Corpus only.
  fuzz(cols, rows) {
    for (let i = 0; i < 20; i++) {
      const kind = this.below(16)
      if (kind < 5) this.fuzzControl(cols, rows)
      else if (kind < 7) this.fuzzRendition()
      else if (kind === 7) this.out.word(this.pick(ESCAPES))
      else if (kind === 8) this.out.byte(this.pick(CONTROLS))
      else if (kind === 9) this.out.word(this.pick(STRINGS))
      else if (kind === 10) this.fuzzMode()
      else if (kind === 11) for (let n = this.below(4); n >= 0; n--) this.out.byte(this.below(256))
      else if (kind === 12) this.out.word(this.pick(UNICODE))
      else this.words(1 + this.below(2))
    }
  }

  parameter(cols, rows) {
    switch (this.below(7)) {
      case 0: return
      case 1: return this.out.number(0)
      case 2: return this.out.number(this.below(cols + 3))
      case 3: return this.out.number(this.below(rows + 3))
      case 4: return this.out.number(999)
      default: return this.out.number(1 + this.below(5))
    }
  }

  fuzzControl(cols, rows) {
    const { out } = this
    const final = this.pick(FINALS)
    const erase = final === 'J' || final === '?J'
    // ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
    if (erase) out.ascii('\x1b[1G')
    out.ascii('\x1b[')
    const prefixed = final.charCodeAt(0) >= 60 && final.charCodeAt(0) <= 63 && final.length > 1
    if (prefixed) out.byte(final.charCodeAt(0))
    if (erase || final === 'K' || final === '?K' || final === 'g') out.number(this.below(5))
    else {
      const count = this.below(4)
      for (let i = 0; i < count; i++) {
        if (i > 0) out.byte(59)
        this.parameter(cols, rows)
      }
    }
    out.ascii(prefixed ? final.slice(1) : final)
  }

  fuzzRendition() {
    const { out } = this
    out.ascii('\x1b[')
    for (let count = this.below(5); count >= 0; count--) {
      const kind = this.below(8)
      if (kind === 0) out.ascii(this.pick(COLORS))
      else if (kind === 1) {
        out.ascii('4:')
        out.number(this.below(8))
      } else if (kind === 2) out.number(90 + this.below(20))
      else out.number(this.below(60))
      if (count > 0) out.byte(59)
    }
    out.byte(109)
  }

  fuzzMode() {
    const { out } = this
    const query = this.below(4) === 0
    if (this.below(5) === 0) {
      out.ascii('\x1b[')
      out.number(this.pick([2, 4, 12, 20, 99]))
    } else {
      out.ascii('\x1b[?')
      out.number(this.pick(MODES))
      if (this.below(4) === 0 && !query) {
        out.byte(59)
        out.number(this.pick(MODES))
      }
    }
    out.ascii(query ? '$p' : this.below(2) === 0 ? 'h' : 'l')
  }
}

const FINALS = ['@', ' @', 'A', ' A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'H', 'I', 'J', '?J', 'K', '?K', 'L', 'M',
  'P', 'S', 'T', 'X', 'Z', '`', 'a', 'b', 'c', '>c', 'd', 'e', 'f', 'g', 'n', '?n', '!p', ' q', 'r', 'r', 's', 'u',
  't', "'}", "'~", '"q', 'y', '=z', '#%x']
const COLORS = ['38;5;200', '48;5;17', '38;2;1;2;3', '48;2;250;128;7', '38:5:99', '48:2::9:8:7', '38:2:9:8:7',
  '58:5:130', '58:2::1:2:3', '58;5;44', '38', '48;5', '38;7', '59', '39', '49', '58;2;5']
const MODES = [1, 2, 3, 6, 6, 7, 9, 12, 25, 45, 45, 47, 66, 1000, 1002, 1003, 1004, 1005, 1006, 1015, 1016, 1047, 1048,
  1049, 2004, 2026, 8, 67, 77]
const CONTROLS = [7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127]
const ESCAPES = encode(['\x1b7', '\x1b8', '\x1bD', '\x1bE', '\x1bH', '\x1bM', '\x1b=', '\x1b>', '\x1bc', '\x1bn',
  '\x1bo', '\x1b|', '\x1b}', '\x1b~', '\x1b%@', '\x1b%G', '\x1b(0', '\x1b(B', '\x1b)0', '\x1b)A', '\x1b*4', '\x1b+5',
  '\x1b-C', '\x1b.R', '\x1b/Q', '\x1b(K', '\x1b(Y', '\x1b(E', '\x1b(6', '\x1b(Z', '\x1b(H', '\x1b(7', '\x1b(=',
  '\x1b(<', '\x1b#8', '\x1b#3', '\x1b\\', '\x1bz', '\x9b2C', '\x84', '\x85', '\x88'])
const STRINGS = encode(['\x1b]0;both\x07', '\x1b]1;icon\x1b\\', '\x1b]2;títle 端\x07', '\x1b]2;aborted\x18', '\x1b]2\x07',
  '\x1b]7;file://host/dir\x07', '\x1b]x;y\x07', '\x1b]8;;https://a.test\x07', '\x1b]8;id=7;https://b.test/x;y\x07',
  '\x1b]8;k=v:id=;https://c.test\x07', '\x1b]8;;\x07', '\x1b]8;x;\x07', '\x1b]8\x07', '\x9d2;c1\x9c',
  '\x1bP$qm\x1b\\', '\x1bP$qr\x1b\\', '\x1bP$q"q\x1b\\', '\x1bP$q"p\x1b\\', '\x1bP$q q\x1b\\', '\x1bP$qz\x1b\\',
  '\x1bP$qr\x18', '\x1bP1;2|x\x1b\\', '\x1bP>q\x1b\\', '\x1bPq#0é\x9c', '\x1b_apc\x1b\\', '\x1b^pm\x9c', '\x1bXsos\x1b\\'])

// The terminal under test and the running record of what it did.
class Session {
  constructor(input, terminal) {
    this.input = input
    this.terminal = terminal
    this.handler = this.terminal._inputHandler
    this.service = this.terminal._bufferService
    // A cell of its own: getNullCell() hands out the one that the buffer fills lines with.
    this.cell = new (this.service.buffer.getNullCell().constructor)()
    this.writes = 0
    this.bytes = 0
    this.resizes = 0
    this.replies = []
    this.replyCount = 0
    this.hash = 17
    this.terminal.onData((reply) => {
      this.replyCount++
      for (let i = 0; i < reply.length; i++) this.add(reply.charCodeAt(i))
      if (input.detail) this.replies.push(reply)
    })
  }

  add(value) {
    this.hash = mix(this.hash, value)
  }

  write(data) {
    this.terminal.writeSync(data)
    this.writes++
    this.bytes += data.length
    const { buffer } = this.service
    const dirty = this.handler._dirtyRowTracker
    this.add(buffer.x)
    this.add(buffer.y)
    this.add(buffer.ybase)
    this.add(buffer.ydisp)
    this.add(buffer.lines.length)
    this.add(dirty.start)
    this.add(dirty.end)
  }

  resize(cols, rows) {
    this.terminal.resize(cols, rows)
    this.resizes++
    const { buffer } = this.service
    this.add(buffer.x)
    this.add(buffer.y)
    this.addLines(buffer, buffer.ybase, buffer.ybase + this.service.rows)
  }

  addText(text) {
    for (let i = 0; i < text.length; i++) this.add(text.charCodeAt(i))
  }

  addLines(buffer, start, end) {
    const { cell } = this
    for (let y = start; y < end; y++) {
      // Some resizes leave fewer lines than the viewport needs (CONTRACT.md).
      if (y >= buffer.lines.length) {
        this.add(-1)
        continue
      }
      const line = buffer.lines.get(y)
      this.add(line.isWrapped ? 1 : 0)
      this.add(line.length)
      for (let x = 0; x < line.length; x++) {
        line.loadCell(x, cell)
        this.add(cell.content)
        this.add(cell.fg)
        this.add(cell.bg)
        if (cell.isCombined()) this.addText(cell.combinedData)
        if (cell.hasExtendedAttrs()) {
          this.add(cell.extended.ext)
          this.add(cell.extended.urlId)
        }
      }
    }
  }

  addBuffer(buffer) {
    this.add(buffer.x)
    this.add(buffer.y)
    this.add(buffer.ybase)
    this.add(buffer.ydisp)
    this.add(buffer.scrollTop)
    this.add(buffer.scrollBottom)
    this.add(buffer.savedX)
    this.add(buffer.savedY)
    for (let x = 0; x < this.service.cols; x++) this.add(buffer.tabs[x] ? 1 : 0)
    this.add(buffer.markers.length)
    this.add(buffer.lines.length)
    this.addLines(buffer, 0, buffer.lines.length)
  }

  finish() {
    const { terminal, handler, service, input } = this
    const { normal, alt, active } = service.buffers
    this.addBuffer(normal)
    this.addBuffer(alt)
    const attributes = handler.getAttrData()
    this.add(attributes.fg)
    this.add(attributes.bg)
    let links = 0
    for (const entry of terminal._oscLinkService._dataByLinkId.values()) {
      links++
      this.add(entry.id)
      this.addText(entry.data.uri)
      for (const marker of entry.lines) this.add(marker.line)
    }
    const { decPrivateModes: modes, modes: ansi } = terminal.coreService
    const result = {
      writes: this.writes,
      bytes: this.bytes,
      resizes: this.resizes,
      cols: service.cols,
      rows: service.rows,
      screen: active === alt ? 'alt' : 'normal',
      cursor: [active.x, active.y],
      base: active.ybase,
      lines: [normal.lines.length, alt.lines.length],
      title: handler._windowTitle,
      links,
      replies: this.replyCount,
      hash: this.hash,
    }
    if (!input.detail) return result
    const text = []
    for (let y = 0; y < active.lines.length; y++) text.push(active.translateBufferLineToString(y, true))
    return {
      ...result,
      icon: handler._iconName,
      answers: this.replies,
      modes: {
        insert: ansi.insertMode,
        convertEol: terminal.options.convertEol,
        applicationCursor: modes.applicationCursorKeys,
        applicationKeypad: modes.applicationKeypad,
        bracketedPaste: modes.bracketedPasteMode,
        origin: modes.origin,
        reverseWraparound: modes.reverseWraparound,
        sendFocus: modes.sendFocus,
        synchronizedOutput: modes.synchronizedOutput,
        wraparound: modes.wraparound,
        cursorHidden: terminal.coreService.isCursorHidden,
        cursorBlink: terminal.options.cursorBlink,
        cursorShape: modes.cursorStyle ?? 'default',
        cursorShapeBlink: modes.cursorBlink ?? false,
        mouse: terminal.coreMouseService.activeProtocol,
        mouseEncoding: terminal.coreMouseService.activeEncoding,
      },
      text,
    }
  }
}

// Scripted writes: strings as they are (UTF-16), or one byte per character (UTF-8 input).
function script(session, input) {
  for (let round = 0; round < input.repeat; round++) {
    for (const text of input.writes) {
      const size = input.split || text.length || 1
      for (let start = 0; start < text.length; start += size) {
        const part = text.slice(start, start + size)
        session.write(input.encoding === 'utf16' ? part : Uint8Array.from(part, (c) => c.charCodeAt(0)))
      }
    }
    for (const [cols, rows] of input.sizes) session.resize(cols, rows)
  }
}

// Generated writes: operations in the order of `schedule` until `bytes` are produced, cut into
// chunks of random size that ignore sequence and character boundaries. Resizes fall between
// chunks, wherever the output happens to be cut.
function generate(session, input) {
  const { schedule, bytes, chunk, resizeEvery, cols, rows } = input
  if (schedule.length === 0) return
  const { service } = session
  const out = new Output()
  const generator = new Generator(mulberry32(input.salt), out)
  let produced = 0
  let size = 1 + generator.below(chunk)
  for (let step = 0; produced < bytes; step++) {
    const before = out.length
    switch (schedule[step % schedule.length]) {
      case 'log': generator.log(); break
      case 'frame': generator.frame(service.cols, service.rows); break
      case 'unicode': generator.unicode(); break
      case 'long': generator.long(); break
      case 'fuzz': generator.fuzz(service.cols, service.rows); break
    }
    produced += out.length - before
    let start = 0
    while (out.length - start >= size) {
      session.write(out.bytes.subarray(start, start + size))
      start += size
      size = 1 + generator.below(chunk)
    }
    out.drop(start)
    if (resizeEvery > 0 && step % resizeEvery === resizeEvery - 1) {
      // Widths in steps of 4: widening by one or two columns can throw in the reference (CONTRACT.md).
      session.resize(4 + 4 * ((cols >> 3) + generator.below(cols >> 2)), Math.max(rows >> 1, 1) + generator.below(rows + 1))
    }
  }
  if (out.length > 0) session.write(out.bytes.subarray(0, out.length))
}

export const program = (open) => (input) => {
  const { cols, rows, scrollback, reflowCursorLine } = input
  const session = new Session(input, open({ cols, rows, scrollback, reflowCursorLine, logLevel: 'off' }))
  script(session, input)
  generate(session, input)
  return session.finish()
}
