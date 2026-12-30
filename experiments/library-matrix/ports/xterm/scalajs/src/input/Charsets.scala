package xterm.input

// National and line-drawing character sets, and the four slots a terminal designates them to.

/** A character set by the characters it replaces. */
final class Charset(pairs: String):
  private val replacements = pairs.grouped(2).map(pair => pair(0).toInt -> pair(1).toInt).toMap

  def translate(code: Int): Int = replacements.getOrElse(code, code)

object Charset:
  private val lineDrawing = Charset("`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·")
  private val british = Charset("#£")
  private val dutch = Charset("#£@¾[i\\½]|{¨|f}¼~´")
  private val finnish = Charset("[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
  private val french = Charset("#£@à[°\\ç]§{é|ù}è~¨")
  private val frenchCanadian = Charset("@à[â\\ç]ê^î`ô{é|ù}è~û")
  private val german = Charset("@§[Ä\\Ö]Ü{ä|ö}ü~ß")
  private val italian = Charset("#£@§[°\\ç]é`ù{à|ò}è~ì")
  private val norwegianDanish = Charset("@Ä[Æ\\Ø]Å^Ü`ä{æ|ø}å~ü")
  private val spanish = Charset("#£@§[¡\\Ñ]¿{°|ñ}ç")
  private val swedish = Charset("@É[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
  private val swiss = Charset("#ù@à[é\\ç]ê^î_è`ô{ä|ö}ü~û")

  /** By the final byte of a designation. US ASCII has no table. */
  val byFinalByte: Map[Char, Option[Charset]] = Map(
    '0' -> Some(lineDrawing),
    'A' -> Some(british),
    '4' -> Some(dutch),
    '5' -> Some(finnish),
    'C' -> Some(finnish),
    'R' -> Some(french),
    'Q' -> Some(frenchCanadian),
    'K' -> Some(german),
    'Y' -> Some(italian),
    '6' -> Some(norwegianDanish),
    'E' -> Some(norwegianDanish),
    'Z' -> Some(spanish),
    '7' -> Some(swedish),
    'H' -> Some(swedish),
    '=' -> Some(swiss),
    'B' -> None
  )

/** The designated sets G0 to G3 and the one in use. */
final class CharsetService:
  private val designated = Array.fill(4)(Option.empty[Charset])
  private var level = 0
  var charset: Option[Charset] = None

  def reset(): Unit =
    charset = None
    level = 0
    designated.mapInPlace(_ => None)

  def setLevel(level: Int): Unit =
    this.level = level
    charset = designated(level)

  def designate(level: Int, value: Option[Charset]): Unit =
    designated(level) = value
    if this.level == level then charset = value
