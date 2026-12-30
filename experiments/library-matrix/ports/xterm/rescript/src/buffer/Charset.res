// National and line-drawing character sets.

// The characters that a set replaces.
type t = Map.t<int, int>

let make = (pairs): t => {
  let charset = Map.make()
  for i in 0 to pairs->String.length / 2 - 1 {
    charset->Map.set(
      pairs->String.charCodeAtUnsafe(2 * i),
      pairs->String.charCodeAtUnsafe(2 * i + 1),
    )
  }
  charset
}

let translate = (charset: t, code) => charset->Map.get(code)->Option.getOr(code)

let lineDrawing = make(
  "`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·",
)
let british = make("#£")
let dutch = make("#£@¾[i\\½]|{¨|f}¼~´")
let finnish = make("[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
let french = make("#£@à[°\\ç]§{é|ù}è~¨")
let frenchCanadian = make("@à[â\\ç]ê^î`ô{é|ù}è~û")
let german = make("@§[Ä\\Ö]Ü{ä|ö}ü~ß")
let italian = make("#£@§[°\\ç]é`ù{à|ò}è~ì")
let norwegianDanish = make("@Ä[Æ\\Ø]Å^Ü`ä{æ|ø}å~ü")
let spanish = make("#£@§[¡\\Ñ]¿{°|ñ}ç")
let swedish = make("@É[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
let swiss = make("#ù@à[é\\ç]ê^î_è`ô{ä|ö}ü~û")

// By the final byte of a designation. US ASCII has no table.
let byFinalByte = [
  ("0", Some(lineDrawing)),
  ("A", Some(british)),
  ("4", Some(dutch)),
  ("5", Some(finnish)),
  ("C", Some(finnish)),
  ("R", Some(french)),
  ("Q", Some(frenchCanadian)),
  ("K", Some(german)),
  ("Y", Some(italian)),
  ("6", Some(norwegianDanish)),
  ("E", Some(norwegianDanish)),
  ("Z", Some(spanish)),
  ("7", Some(swedish)),
  ("H", Some(swedish)),
  ("=", Some(swiss)),
  ("B", None),
]

// The designated sets G0 to G3 and the one in use.
module Slots = {
  type charset = t
  type t = {
    mutable charset: option<charset>,
    mutable level: int,
    designated: array<option<charset>>,
  }

  let make = () => {charset: None, level: 0, designated: Array.make(~length=4, None)}

  let reset = slots => {
    slots.charset = None
    slots.level = 0
    slots.designated->Array.fill(None)
  }

  let setLevel = (slots, level) => {
    slots.level = level
    slots.charset = slots.designated[level]->Option.flatMap(charset => charset)
  }

  let designate = (slots, level, charset) => {
    slots.designated[level] = charset
    if slots.level === level {
      slots.charset = charset
    }
  }
}
