import 'dart:typed_data';

import '../input/char_widths.dart';
import 'params.dart';
import 'string_parsers.dart';
import 'transition_table.dart';

typedef CsiHandler = bool Function(Params params);
typedef EscHandler = void Function();
typedef PrintHandler = void Function(Uint32List codepoints, int start, int end);

/// Prefix, intermediates and final byte of a sequence, one byte each.
int _identifier(String id) => id.codeUnits.fold(0, (identifier, byte) => identifier << 8 | byte);

class EscapeSequenceParser {
  EscapeSequenceParser({required this._print}) {
    _params.reset();
    // The second half of a string terminator, ESC \.
    onEsc(r'\', () {});
  }

  final PrintHandler _print;
  final Map<int, void Function()> _executeHandlers = {};
  final Map<int, List<CsiHandler>> _csiHandlers = {};
  final Map<int, EscHandler> _escHandlers = {};
  final _osc = OscParser();
  final _dcs = DcsParser();

  var _state = ParserState.ground;
  final _params = Params();
  int _collect = 0;

  /// The character that a combining character would join, if one was just printed.
  CharProperties preceding = CharProperties.none;

  void onCsi(String id, CsiHandler handler) => (_csiHandlers[_identifier(id)] ??= []).add(handler);
  void onEsc(String id, EscHandler handler) => _escHandlers[_identifier(id)] = handler;
  void onExecute(int code, void Function() handler) => _executeHandlers[code] = handler;
  void onOsc(int id, OscHandler handler) => _osc.register(id, handler);
  void onDcs(String id, DcsHandler handler) => _dcs.register(_identifier(id), handler);

  void reset() {
    _state = ParserState.ground;
    _osc.reset();
    _dcs.reset();
    _clear();
    preceding = CharProperties.none;
  }

  void _clear() {
    _params.reset();
    _collect = 0;
  }

  /// Runs the handlers of a control sequence. Unknown sequences are ignored.
  void _dispatchCsi(int code) {
    final handlers = _csiHandlers[_collect << 8 | code];
    if (handlers == null) return;
    for (var i = handlers.length - 1; i >= 0; i--) {
      if (handlers[i](_params)) return;
    }
  }

  void parse(Uint32List data, int length) {
    final table = vt500TransitionTable;
    for (var i = 0; i < length; i++) {
      final code = data[i];
      final transition = table.lookup(_state, code);
      var next = TransitionTable.stateOf(transition);
      switch (TransitionTable.actionOf(transition)) {
        case .print:
          // Printable characters are handed over in runs.
          var end = i + 1;
          while (end < length && _isPrintable(data[end])) {
            end++;
          }
          _print(data, i, end);
          i = end - 1;
        case .execute:
          _executeHandlers[code]?.call();
          preceding = CharProperties.none;
        case .ignore:
        case .error:
          break;
        case .csiDispatch:
          _dispatchCsi(code);
          preceding = CharProperties.none;
        case .param:
          var digit = code;
          do {
            switch (digit) {
              case 0x3b:
                _params.addParam(0);
              case 0x3a:
                _params.addSubParam(-1);
              default:
                _params.addDigit(digit - 48);
            }
          } while (++i < length && (digit = data[i]) > 0x2f && digit < 0x3c);
          i--;
        case .collect:
          _collect = _collect << 8 | code;
        case .escDispatch:
          _escHandlers[_collect << 8 | code]?.call();
          preceding = CharProperties.none;
        case .clear:
          _clear();
        case .dcsHook:
          _dcs.hook(_collect << 8 | code, _params);
        case .dcsPut:
          var end = i + 1;
          while (end < length && !_endsDcsRun(data[end])) {
            end++;
          }
          _dcs.put(data, i, end);
          i = end - 1;
        case .dcsUnhook:
          _dcs.unhook(code != 0x18 && code != 0x1a);
          if (code == 0x1b) next = .escape;
          _clear();
          preceding = CharProperties.none;
        case .oscStart:
          _osc.start();
        case .oscPut:
          var end = i + 1;
          while (end < length && !_endsOscRun(data[end])) {
            end++;
          }
          _osc.put(data, i, end);
          i = end - 1;
        case .oscEnd:
          _osc.end(code != 0x18 && code != 0x1a);
          if (code == 0x1b) next = .escape;
          _clear();
          preceding = CharProperties.none;
      }
      _state = next;
    }
  }

  static bool _isPrintable(int code) => code >= 0x20 && (code <= 0x7e || code >= nonAsciiPrintable);

  static bool _endsDcsRun(int code) =>
      code == 0x18 || code == 0x1a || code == 0x1b || (code > 0x7f && code < nonAsciiPrintable);

  static bool _endsOscRun(int code) => code < 0x20 || (code > 0x7f && code < nonAsciiPrintable);
}
