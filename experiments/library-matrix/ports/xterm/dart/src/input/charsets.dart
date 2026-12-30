/// National and line-drawing character sets, and the four slots a terminal designates them to.
library;

typedef Charset = Map<int, int>;

/// Pairs of a character and its replacement.
Charset _charset(String pairs) => {
  for (var i = 0; i < pairs.length; i += 2) pairs.codeUnitAt(i): pairs.codeUnitAt(i + 1),
};

final _lineDrawing = _charset(r"`◆a▒b␉c␌d␍e␊f°g±h␤i␋j┘k┐l┌m└n┼o⎺p⎻q─r⎼s⎽t├u┤v┴w┬x│y≤z≥{π|≠}£~·");
final _british = _charset(r"#£");
final _dutch = _charset(r"#£@¾[i\½]|{¨|f}¼~´");
final _finnish = _charset(r"[Ä\Ö]Å^Ü`é{ä|ö}å~ü");
final _french = _charset(r"#£@à[°\ç]§{é|ù}è~¨");
final _frenchCanadian = _charset(r"@à[â\ç]ê^î`ô{é|ù}è~û");
final _german = _charset(r"@§[Ä\Ö]Ü{ä|ö}ü~ß");
final _italian = _charset(r"#£@§[°\ç]é`ù{à|ò}è~ì");
final _norwegianDanish = _charset(r"@Ä[Æ\Ø]Å^Ü`ä{æ|ø}å~ü");
final _spanish = _charset(r"#£@§[¡\Ñ]¿{°|ñ}ç");
final _swedish = _charset(r"@É[Ä\Ö]Å^Ü`é{ä|ö}å~ü");
final _swiss = _charset(r"#ù@à[é\ç]ê^î_è`ô{ä|ö}ü~û");

/// By the final byte of a designation. US ASCII has no table.
final Map<String, Charset?> charsets = {
  '0': _lineDrawing,
  'A': _british,
  '4': _dutch,
  '5': _finnish,
  'C': _finnish,
  'R': _french,
  'Q': _frenchCanadian,
  'K': _german,
  'Y': _italian,
  '6': _norwegianDanish,
  'E': _norwegianDanish,
  'Z': _spanish,
  '7': _swedish,
  'H': _swedish,
  '=': _swiss,
  'B': null,
};

/// The designated sets G0 to G3 and the one in use.
class CharsetService {
  Charset? charset;
  int _level = 0;
  final List<Charset?> _charsets = List.filled(4, null);

  void reset() {
    charset = null;
    _level = 0;
    _charsets.fillRange(0, 4, null);
  }

  void setLevel(int level) {
    _level = level;
    charset = _charsets[level];
  }

  void designate(int level, Charset? value) {
    _charsets[level] = value;
    if (_level == level) charset = value;
  }
}
