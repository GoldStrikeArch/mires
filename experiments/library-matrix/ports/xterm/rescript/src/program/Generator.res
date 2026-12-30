// Realistic terminal output, one operation at a time.
open Output

type t = {
  random: Random.t,
  out: Output.t,
  mutable fullScreen: bool,
}

let make = seed => {random: Random.make(seed), out: Output.make(), fullScreen: false}

let repeat = (count, f) =>
  for _ in 1 to count {
    f()
  }

let words = ({random, out}, count) =>
  for i in 0 to count - 1 {
    if i > 0 {
      out->byte(32)
    }
    out->word(random->Random.pick(Vocabulary.phrases))
  }

// Leaves the alternate screen before anything that belongs to the shell.
let shell = generator =>
  if generator.fullScreen {
    generator.fullScreen = false
    generator.out->ascii(
      "\x1b[?25h\x1b[?1049l\x1b[23;0;0t\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?1l\x1b>",
    )
  }

let logLine = ({random, out} as generator) => {
  out->ascii("\x1b[90m2026-01-")
  out->number(10 + random->Random.below(20))
  out->byte(84)
  out->number(10 + random->Random.below(14))
  out->byte(58)
  out->number(10 + random->Random.below(50))
  out->ascii("Z\x1b[39m ")
  let {color, name} = random->Random.pick(Vocabulary.levels)
  out->ascii("\x1b[1;")
  out->number(color)
  out->byte(109)
  out->word(name)
  out->ascii("\x1b[0m ")
  out->csi2(38, 5, ";")
  out->number(random->Random.below(256))
  out->byte(109)
  out->word(random->Random.pick(Vocabulary.phrases))
  out->ascii("\x1b[m ")
  generator->words(1 + random->Random.below(4))
  switch random->Random.below(8) {
  | 0 =>
    out->ascii(" \x1b]8;id=")
    out->number(random->Random.below(20))
    out->ascii(";https://example.test/")
    out->word(random->Random.pick(Vocabulary.phrases))
    out->ascii("\x1b\\\x1b[4mopen\x1b[24m\x1b]8;;\x1b\\")
  | 1 =>
    repeat(3, () => {
      out->ascii("\r\x1b[K\x1b[32m[")
      out->csi(1 + random->Random.below(20), "C")
      out->ascii("] ")
      out->number(random->Random.below(100))
      out->ascii("%\x1b[0m")
    })
  | _ =>
    repeat(random->Random.below(3), () => {
      out->ascii(" \x1b[3;38;2;")
      out->number(random->Random.below(256))
      out->byte(59)
      out->number(random->Random.below(256))
      out->byte(59)
      out->number(random->Random.below(256))
      out->byte(109)
      out->word(random->Random.pick(Vocabulary.keys))
      out->ascii("\x1b[23;39m=")
      out->number(random->Random.below(100000))
    })
  }
  out->ascii("\r\n")
}

// Eight log lines: palette, 256-colour and truecolor attributes, a link, a progress line.
let log = generator => {
  generator->shell
  repeat(8, () => generator->logLine)
}

let tableRow = ({random, out} as generator, row, cols) => {
  out->csi2(row, 1, "H\x1b(0x\x1b(B")
  out->csi2(38, 5, ";")
  out->number(random->Random.below(256))
  out->byte(109)
  out->number(1000 + random->Random.below(60000))
  out->ascii("\x1b[39m")
  out->csi(12, "G")
  out->word(random->Random.pick(Vocabulary.phrases))
  out->csi(4, "X")
  out->csi(2 + random->Random.below(6), "C")
  out->csi2(48, 5, ";")
  out->number(16 + random->Random.below(216))
  out->ascii("m ")
  out->csi(1 + random->Random.below(12), "b\x1b[49m ")
  generator->words(1 + random->Random.below(2))
  out->ascii("\x1b[K")
  out->csi2(row, cols, "H\x1b(0x\x1b(B")
}

// One frame of a full-screen program: borders in the line-drawing charset, cursor addressing,
// repeated characters, a scroll region, inserted and deleted lines and characters.
let frame = ({random, out} as generator, cols, rows) => {
  if !generator.fullScreen {
    generator.fullScreen = true
    out->ascii("\x1b[?1049h\x1b[22;0;0t\x1b[?1h\x1b=\x1b[?2004h\x1b[?1002h\x1b[?1006h\x1b]2;")
    out->word(random->Random.pick(Vocabulary.phrases))
    out->ascii(" - monitor\x07")
  }
  out->ascii("\x1b[?2026h\x1b[?25l\x1b[H\x1b[7m ")
  generator->words(2)
  out->ascii("\x1b[K\x1b[0m\x1b[2;1H\x1b(0lq")
  out->csi(Math.Int.max(cols - 3, 1), "bk\x1b(B")
  for row in 3 to rows - 2 {
    generator->tableRow(row, cols)
  }
  if rows > 6 {
    out->csi2(4, rows - 2, "r")
    out->csi2(rows - 2, 2, "H\n")
    generator->words(1)
    out->csi2(5, 3, "H")
    out->csi(1 + random->Random.below(2), "M")
    out->csi(1 + random->Random.below(2), "L")
    generator->words(1)
    out->ascii("\x1b[4;1H\x1bM\x1b[r")
  }
  out->csi2(Math.Int.max(rows - 1, 1), 1, "H\x1b7")
  generator->words(1)
  out->ascii("\x1b8\x1b[4h> \x1b[4l")
  out->csi(1 + random->Random.below(4), "@")
  out->csi(1 + random->Random.below(4), "P")
  out->csi2(rows, 1, "H\x1b[48;2;")
  out->number(random->Random.below(256))
  out->ascii(";40;80;97m\t")
  generator->words(1)
  out->ascii("\x1b[K\x1b[m\x1b[?2026l")
}

// Three lines of mixed scripts with extended underline attributes.
let unicode = ({random, out} as generator) => {
  generator->shell
  repeat(3, () => {
    switch random->Random.below(4) {
    | 0 =>
      out->csi(4, ":3;58:5:")
      out->number(random->Random.below(256))
      out->byte(109)
    | 1 =>
      out->ascii("\x1b[9;53;58:2::")
      out->number(random->Random.below(256))
      out->ascii(":20:30m")
    | _ => ()
    }
    repeat(6 + random->Random.below(20), () => {
      out->word(random->Random.pick(Vocabulary.unicodeWords))
      if random->Random.below(3) > 0 {
        out->byte(32)
      }
    })
    out->ascii("\x1b[0m\r\n")
  })
}

// One logical line that wraps over many rows, plain or with wide characters.
let long = ({random, out} as generator) => {
  generator->shell
  let isWide = random->Random.below(3) === 0
  repeat(10 + random->Random.below(40), () => {
    let words =
      isWide && random->Random.below(4) === 0 ? Vocabulary.unicodeWords : Vocabulary.phrases
    out->word(random->Random.pick(words))
    out->byte(32)
  })
  out->ascii("\r\n")
}
