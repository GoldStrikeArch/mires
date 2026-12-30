// The random part of the corpus: any sequence, valid or not.
open Output

let finals = [
  "@",
  " @",
  "A",
  " A",
  "B",
  "C",
  "D",
  "E",
  "F",
  "G",
  "H",
  "H",
  "I",
  "J",
  "?J",
  "K",
  "?K",
  "L",
  "M",
  "P",
  "S",
  "T",
  "X",
  "Z",
  "`",
  "a",
  "b",
  "c",
  ">c",
  "d",
  "e",
  "f",
  "g",
  "n",
  "?n",
  "!p",
  " q",
  "r",
  "r",
  "s",
  "u",
  "t",
  "'}",
  "'~",
  "\"q",
  "y",
  "=z",
  "#%x",
]

let colors = [
  "38;5;200",
  "48;5;17",
  "38;2;1;2;3",
  "48;2;250;128;7",
  "38:5:99",
  "48:2::9:8:7",
  "38:2:9:8:7",
  "58:5:130",
  "58:2::1:2:3",
  "58;5;44",
  "38",
  "48;5",
  "38;7",
  "59",
  "39",
  "49",
  "58;2;5",
]

let modes = [
  1,
  2,
  3,
  6,
  6,
  7,
  9,
  12,
  25,
  45,
  45,
  47,
  66,
  1000,
  1002,
  1003,
  1004,
  1005,
  1006,
  1015,
  1016,
  1047,
  1048,
  1049,
  2004,
  2026,
  8,
  67,
  77,
]

let controls = [7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 24, 26, 27, 127]

let escapes = Vocabulary.encode([
  "\x1b7",
  "\x1b8",
  "\x1bD",
  "\x1bE",
  "\x1bH",
  "\x1bM",
  "\x1b=",
  "\x1b>",
  "\x1bc",
  "\x1bn",
  "\x1bo",
  "\x1b|",
  "\x1b}",
  "\x1b~",
  "\x1b%@",
  "\x1b%G",
  "\x1b(0",
  "\x1b(B",
  "\x1b)0",
  "\x1b)A",
  "\x1b*4",
  "\x1b+5",
  "\x1b-C",
  "\x1b.R",
  "\x1b/Q",
  "\x1b(K",
  "\x1b(Y",
  "\x1b(E",
  "\x1b(6",
  "\x1b(Z",
  "\x1b(H",
  "\x1b(7",
  "\x1b(=",
  "\x1b(<",
  "\x1b#8",
  "\x1b#3",
  "\x1b\\",
  "\x1bz",
  "\u009b2C",
  "\u0084",
  "\u0085",
  "\u0088",
])

let strings = Vocabulary.encode([
  "\x1b]0;both\x07",
  "\x1b]1;icon\x1b\\",
  "\x1b]2;títle 端\x07",
  "\x1b]2;aborted\x18",
  "\x1b]2\x07",
  "\x1b]7;file://host/dir\x07",
  "\x1b]x;y\x07",
  "\x1b]8;;https://a.test\x07",
  "\x1b]8;id=7;https://b.test/x;y\x07",
  "\x1b]8;k=v:id=;https://c.test\x07",
  "\x1b]8;;\x07",
  "\x1b]8;x;\x07",
  "\x1b]8\x07",
  "\u009d2;c1\u009c",
  "\x1bP$qm\x1b\\",
  "\x1bP$qr\x1b\\",
  "\x1bP$q\"q\x1b\\",
  "\x1bP$q\"p\x1b\\",
  "\x1bP$q q\x1b\\",
  "\x1bP$qz\x1b\\",
  "\x1bP$qr\x18",
  "\x1bP1;2|x\x1b\\",
  "\x1bP>q\x1b\\",
  "\x1bPq#0é\u009c",
  "\x1b_apc\x1b\\",
  "\x1b^pm\u009c",
  "\x1bXsos\x1b\\",
])

let ansiModes = [2, 4, 12, 20, 99]

let parameter = ({random, out}: Generator.t, cols, rows) =>
  switch random->Random.below(7) {
  | 0 => ()
  | 1 => out->number(0)
  | 2 => out->number(random->Random.below(cols + 3))
  | 3 => out->number(random->Random.below(rows + 3))
  | 4 => out->number(999)
  | _ => out->number(1 + random->Random.below(5))
  }

let control = ({random, out} as generator: Generator.t, cols, rows) => {
  let sequence = random->Random.pick(finals)
  let isErase = sequence === "J" || sequence === "?J"

  // ED 1 with the cursor in the last column can throw in the reference (CONTRACT.md).
  if isErase {
    out->ascii("\x1b[1G")
  }
  out->ascii("\x1b[")
  let first = sequence->String.charCodeAtUnsafe(0)
  let isPrefixed = sequence->String.length > 1 && first >= 0x3c && first <= 0x3f
  if isPrefixed {
    out->byte(first)
  }
  if isErase || sequence === "K" || sequence === "?K" || sequence === "g" {
    out->number(random->Random.below(5))
  } else {
    for i in 0 to random->Random.below(4) - 1 {
      if i > 0 {
        out->byte(59)
      }
      generator->parameter(cols, rows)
    }
  }
  out->ascii(isPrefixed ? sequence->String.slice(~start=1) : sequence)
}

let rendition = ({random, out}: Generator.t) => {
  out->ascii("\x1b[")
  for left in random->Random.below(5) downto 0 {
    switch random->Random.below(8) {
    | 0 => out->ascii(random->Random.pick(colors))
    | 1 =>
      out->ascii("4:")
      out->number(random->Random.below(8))
    | 2 => out->number(90 + random->Random.below(20))
    | _ => out->number(random->Random.below(60))
    }
    if left > 0 {
      out->byte(59)
    }
  }
  out->byte(109)
}

let mode = ({random, out}: Generator.t) => {
  let isQuery = random->Random.below(4) === 0
  if random->Random.below(5) === 0 {
    out->ascii("\x1b[")
    out->number(random->Random.pick(ansiModes))
  } else {
    out->ascii("\x1b[?")
    out->number(random->Random.pick(modes))
    if random->Random.below(4) === 0 && !isQuery {
      out->byte(59)
      out->number(random->Random.pick(modes))
    }
  }
  let final = if isQuery {
    "$p"
  } else if random->Random.below(2) === 0 {
    "h"
  } else {
    "l"
  }
  out->ascii(final)
}

// Twenty random sequences, malformed ones and invalid UTF-8 included.
let fuzz = ({random, out} as generator: Generator.t, cols, rows) =>
  Generator.repeat(20, () =>
    switch random->Random.below(16) {
    | 0 | 1 | 2 | 3 | 4 => generator->control(cols, rows)
    | 5 | 6 => generator->rendition
    | 7 => out->word(random->Random.pick(escapes))
    | 8 => out->byte(random->Random.pick(controls))
    | 9 => out->word(random->Random.pick(strings))
    | 10 => generator->mode
    | 11 =>
      Generator.repeat(random->Random.below(4) + 1, () => out->byte(random->Random.below(256)))
    | 12 => out->word(random->Random.pick(Vocabulary.unicodeWords))
    | _ => generator->Generator.words(1 + random->Random.below(2))
    }
  )
