import 'charsets.dart';
import 'cursor.dart';
import 'editing.dart';
import 'input_handler.dart';
import 'mode_handlers.dart';
import 'print.dart';
import 'rendition.dart';
import 'reports.dart';

/// Intermediates that designate a character set, with the slot they designate it to.
const _charsetSlots = {'(': 0, ')': 1, '*': 2, '+': 3, '-': 1, '.': 2};

/// Which sequence runs which handler.
extension HandlerRegistration on InputHandler {
  void registerHandlers() {
    _registerCsi();
    _registerExecute();
    _registerEsc();
    parser
      ..onOsc(0, (data) => setTitle(data) && setIconName(data))
      ..onOsc(1, setIconName)
      ..onOsc(2, setTitle)
      ..onOsc(8, setHyperlink)
      ..onDcs(r'$q', requestStatusString);
  }

  void _registerCsi() {
    parser
      ..onCsi('@', insertChars)
      ..onCsi(' @', scrollLeft)
      ..onCsi('A', cursorUp)
      ..onCsi(' A', scrollRight)
      ..onCsi('B', cursorDown)
      ..onCsi('C', cursorForward)
      ..onCsi('D', cursorBackward)
      ..onCsi('E', cursorNextLine)
      ..onCsi('F', cursorPrecedingLine)
      ..onCsi('G', cursorCharAbsolute)
      ..onCsi('H', cursorPosition)
      ..onCsi('I', cursorForwardTab)
      ..onCsi('J', eraseInDisplay)
      ..onCsi('?J', (params) => eraseInDisplay(params, respectProtect: true))
      ..onCsi('K', eraseInLine)
      ..onCsi('?K', (params) => eraseInLine(params, respectProtect: true))
      ..onCsi('L', insertLines)
      ..onCsi('M', deleteLines)
      ..onCsi('P', deleteChars)
      ..onCsi('S', scrollUp)
      ..onCsi('T', scrollDown)
      ..onCsi('X', eraseChars)
      ..onCsi('Z', cursorBackwardTab)
      ..onCsi('`', cursorCharAbsolute)
      ..onCsi('a', cursorForward)
      ..onCsi('b', repeatPrecedingCharacter)
      ..onCsi('c', deviceAttributesPrimary)
      ..onCsi('>c', deviceAttributesSecondary)
      ..onCsi('d', linePositionAbsolute)
      ..onCsi('e', verticalPositionRelative)
      ..onCsi('f', cursorPosition)
      ..onCsi('g', tabClear)
      ..onCsi('h', (params) => changeMode(params, enabled: true))
      ..onCsi('?h', setModePrivate)
      ..onCsi('l', (params) => changeMode(params, enabled: false))
      ..onCsi('?l', resetModePrivate)
      ..onCsi('m', charAttributes)
      ..onCsi('n', deviceStatus)
      ..onCsi('?n', deviceStatusPrivate)
      ..onCsi('!p', softReset)
      ..onCsi(' q', setCursorStyle)
      ..onCsi('r', setScrollRegion)
      ..onCsi('s', (_) {
        saveCursor();
        return true;
      })
      ..onCsi('u', (_) {
        restoreCursor();
        return true;
      })
      ..onCsi("'}", insertColumns)
      ..onCsi("'~", deleteColumns)
      ..onCsi('"q', selectProtected)
      ..onCsi(r'$p', requestMode)
      ..onCsi(r'?$p', requestModePrivate);
  }

  void _registerExecute() {
    parser
      ..onExecute(0x08, backspace)
      ..onExecute(0x09, tab)
      ..onExecute(0x0a, lineFeed)
      ..onExecute(0x0b, lineFeed)
      ..onExecute(0x0c, lineFeed)
      ..onExecute(0x0d, carriageReturn)
      ..onExecute(0x0e, () => charsetService.setLevel(1))
      ..onExecute(0x0f, () => charsetService.setLevel(0))
      ..onExecute(0x84, index)
      ..onExecute(0x85, nextLine)
      ..onExecute(0x88, tabSet);
  }

  void _registerEsc() {
    void selectDefaultCharset() {
      charsetService
        ..setLevel(0)
        ..designate(0, null);
    }

    parser
      ..onEsc('7', saveCursor)
      ..onEsc('8', restoreCursor)
      ..onEsc('D', index)
      ..onEsc('E', nextLine)
      ..onEsc('H', tabSet)
      ..onEsc('M', reverseIndex)
      ..onEsc('=', () => modes.applicationKeypad = true)
      ..onEsc('>', () => modes.applicationKeypad = false)
      ..onEsc('c', fullReset)
      ..onEsc('n', () => charsetService.setLevel(2))
      ..onEsc('o', () => charsetService.setLevel(3))
      ..onEsc('|', () => charsetService.setLevel(3))
      ..onEsc('}', () => charsetService.setLevel(2))
      ..onEsc('~', () => charsetService.setLevel(1))
      ..onEsc('%@', selectDefaultCharset)
      ..onEsc('%G', selectDefaultCharset)
      ..onEsc('#8', screenAlignmentPattern);
    for (final MapEntry(key: finalByte, value: charset) in charsets.entries) {
      for (final MapEntry(key: intermediate, value: slot) in _charsetSlots.entries) {
        parser.onEsc('$intermediate$finalByte', () => charsetService.designate(slot, charset));
      }
    }
  }
}
