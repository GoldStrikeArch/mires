// Package charset has the national and line-drawing character sets.
package charset

// Charset maps the characters that a set replaces. US ASCII is nil.
type Charset map[rune]rune

func newCharset(pairs string) Charset {
	runes := []rune(pairs)
	charset := make(Charset, len(runes)/2)
	for i := 0; i < len(runes); i += 2 {
		charset[runes[i]] = runes[i+1]
	}
	return charset
}

// Translate returns the character that is shown for a code.
func (c Charset) Translate(code rune) rune {
	if replacement, ok := c[code]; ok {
		return replacement
	}
	return code
}

var (
	lineDrawing     = newCharset("`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·")
	british         = newCharset("#£")
	dutch           = newCharset("#£@¾[i\\½]|{¨|f}¼~´")
	finnish         = newCharset("[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
	french          = newCharset("#£@à[°\\ç]§{é|ù}è~¨")
	frenchCanadian  = newCharset("@à[â\\ç]ê^î`ô{é|ù}è~û")
	german          = newCharset("@§[Ä\\Ö]Ü{ä|ö}ü~ß")
	italian         = newCharset("#£@§[°\\ç]é`ù{à|ò}è~ì")
	norwegianDanish = newCharset("@Ä[Æ\\Ø]Å^Ü`ä{æ|ø}å~ü")
	spanish         = newCharset("#£@§[¡\\Ñ]¿{°|ñ}ç")
	swedish         = newCharset("@É[Ä\\Ö]Å^Ü`é{ä|ö}å~ü")
	swiss           = newCharset("#ù@à[é\\ç]ê^î_è`ô{ä|ö}ü~û")
)

// ByFinalByte has the character sets by the final byte of their designation.
var ByFinalByte = map[byte]Charset{
	'0': lineDrawing,
	'A': british,
	'4': dutch,
	'5': finnish,
	'C': finnish,
	'R': french,
	'Q': frenchCanadian,
	'K': german,
	'Y': italian,
	'6': norwegianDanish,
	'E': norwegianDanish,
	'Z': spanish,
	'7': swedish,
	'H': swedish,
	'=': swiss,
	'B': nil,
}
