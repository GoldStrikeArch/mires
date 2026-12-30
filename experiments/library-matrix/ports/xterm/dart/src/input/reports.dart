import '../parser/params.dart';
import 'input_handler.dart';

/// What DECRQM answers for a mode.
enum _ModeState {
  notRecognized,
  set,
  reset,
  permanentlySet,
  permanentlyReset;

  static _ModeState of(bool value) => value ? set : reset;
}

/// Titles, links and answers to queries.
extension ReportHandlers on InputHandler {
  bool deviceAttributesPrimary(Params params) {
    if (params[0] == 0) onReply('\x1b[?1;2c');
    return true;
  }

  bool deviceAttributesSecondary(Params params) {
    if (params[0] == 0) onReply('\x1b[>0;276;0c');
    return true;
  }

  bool deviceStatus(Params params) {
    switch (params[0]) {
      case 5:
        onReply('\x1b[0n');
      case 6:
        onReply('\x1b[${buffer.y + 1};${buffer.x + 1}R');
    }
    return true;
  }

  bool deviceStatusPrivate(Params params) {
    if (params[0] == 6) onReply('\x1b[?${buffer.y + 1};${buffer.x + 1}R');
    return true;
  }

  bool requestMode(Params params) {
    final mode = params[0];
    final _ModeState state = switch (mode) {
      2 => .permanentlyReset,
      4 => .of(modes.insert),
      12 => .permanentlySet,
      20 => .of(convertEol),
      _ => .notRecognized,
    };
    onReply('\x1b[$mode;${state.index}\$y');
    return true;
  }

  bool requestModePrivate(Params params) {
    final mode = params[0];
    final _ModeState state = switch (mode) {
      1 => .of(modes.applicationCursorKeys),
      6 => .of(modes.origin),
      7 => .of(modes.wraparound),
      8 => .permanentlySet,
      9 => .of(mouseProtocol == .x10),
      12 => .of(cursorBlink),
      25 => .of(!cursorHidden),
      45 => .of(modes.reverseWraparound),
      66 => .of(modes.applicationKeypad),
      67 || 1005 || 1015 => .permanentlyReset,
      1000 => .of(mouseProtocol == .vt200),
      1002 => .of(mouseProtocol == .drag),
      1003 => .of(mouseProtocol == .any),
      1004 => .of(modes.sendFocus),
      1006 => .of(mouseEncoding == .sgr),
      1016 => .of(mouseEncoding == .sgrPixels),
      1048 => .set,
      47 || 1047 || 1049 => .of(service.buffers.isAlternate),
      2004 => .of(modes.bracketedPaste),
      2026 => .of(modes.synchronizedOutput),
      _ => .notRecognized,
    };
    onReply('\x1b[?$mode;${state.index}\$y');
    return true;
  }

  /// DECRQSS.
  bool requestStatusString(String data, Params params) {
    final status = switch (data) {
      '"q' => 'P1\$r${attributes.isProtected ? 1 : 0}"q',
      '"p' => r'P1$r61;1"p',
      'r' => 'P1\$r${buffer.scrollTop + 1};${buffer.scrollBottom + 1}r',
      'm' => r'P1$r0m',
      // The style option is a block, 2, or 1 if it blinks.
      ' q' => 'P1\$r${cursorBlink ? 1 : 2} q',
      _ => r'P0$r',
    };
    onReply('\x1b$status\x1b\\');
    return true;
  }

  bool setTitle(String data) {
    windowTitle = data;
    return true;
  }

  bool setIconName(String data) {
    iconName = data;
    return true;
  }

  /// OSC 8: `params;uri` opens a link and `;` closes it.
  bool setHyperlink(String data) {
    final separator = data.indexOf(';');
    if (separator == -1) return true;
    final params = data.substring(0, separator).trim();
    final uri = data.substring(separator + 1);
    if (uri.isNotEmpty) {
      _openHyperlink(params, uri);
      return true;
    }
    if (params.isNotEmpty) return false;
    _closeHyperlink();
    return true;
  }

  void _openHyperlink(String params, String uri) {
    if (attributes.extended.urlId != 0) _closeHyperlink();
    var id = params.split(':').where((param) => param.startsWith('id=')).firstOrNull?.substring(3);
    if (id == '') id = null;
    final urlId = links.register(buffer.markers, id: id, uri: uri, row: buffer.row);
    attributes.updateExtended(attributes.extended.copyWith(urlId: urlId));
  }

  void _closeHyperlink() => attributes.updateExtended(attributes.extended.copyWith(urlId: 0));
}
