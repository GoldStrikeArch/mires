import '../buffer/attributes.dart';
import '../buffer/buffer.dart';
import '../parser/params.dart';
import 'cursor.dart';
import 'input_handler.dart';
import 'modes.dart';

/// Setting and resetting modes.
extension ModeHandlers on InputHandler {
  /// SM and RM.
  bool changeMode(Params params, {required bool enabled}) {
    for (var i = 0; i < params.length; i++) {
      switch (params[i]) {
        case 4:
          modes.insert = enabled;
        case 20:
          convertEol = enabled;
      }
    }
    return true;
  }

  /// DECSET.
  bool setModePrivate(Params params) {
    for (var i = 0; i < params.length; i++) {
      switch (params[i]) {
        case 1:
          modes.applicationCursorKeys = true;
        case 2:
          for (var level = 0; level < 4; level++) {
            charsetService.designate(level, null);
          }
        case 6:
          modes.origin = true;
          setCursor(0, 0);
        case 7:
          modes.wraparound = true;
        case 9:
          mouseProtocol = .x10;
        case 12:
          cursorBlink = true;
        case 25:
          cursorHidden = false;
        case 45:
          modes.reverseWraparound = true;
        case 66:
          modes.applicationKeypad = true;
        case 1000:
          mouseProtocol = .vt200;
        case 1002:
          mouseProtocol = .drag;
        case 1003:
          mouseProtocol = .any;
        case 1004:
          modes.sendFocus = true;
        case 1006:
          mouseEncoding = .sgr;
        case 1016:
          mouseEncoding = .sgrPixels;
        case 1048:
          saveCursor();
        case final mode && (47 || 1047 || 1049):
          if (mode == 1049) saveCursor();
          if (service.buffers.activateAlternate(eraseAttributes)) markScrollRegion();
        case 2004:
          modes.bracketedPaste = true;
        case 2026:
          modes.synchronizedOutput = true;
      }
    }
    return true;
  }

  /// DECRST.
  bool resetModePrivate(Params params) {
    for (var i = 0; i < params.length; i++) {
      switch (params[i]) {
        case 1:
          modes.applicationCursorKeys = false;
        case 6:
          modes.origin = false;
          setCursor(0, 0);
        case 7:
          modes.wraparound = false;
        case 12:
          cursorBlink = false;
        case 25:
          cursorHidden = true;
        case 45:
          modes.reverseWraparound = false;
        case 66:
          modes.applicationKeypad = false;
        case 9 || 1000 || 1002 || 1003:
          mouseProtocol = .none;
        case 1004:
          modes.sendFocus = false;
        case 1006 || 1016:
          mouseEncoding = .standard;
        case 1048:
          restoreCursor();
        case final mode && (47 || 1047 || 1049):
          if (service.buffers.activateNormal()) markScrollRegion();
          if (mode == 1049) restoreCursor();
        case 2004:
          modes.bracketedPaste = false;
        case 2026:
          modes.synchronizedOutput = false;
      }
    }
    return true;
  }

  /// DECSCUSR.
  bool setCursorStyle(Params params) {
    final style = params[0];
    if (style == 0) {
      modes.cursorShape = null;
      modes.cursorShapeBlink = false;
      return true;
    }
    if (style <= 6) modes.cursorShape = CursorShape.values[(style - 1) >> 1];
    modes.cursorShapeBlink = style.isOdd;
    return true;
  }

  /// DECSTR.
  bool softReset(Params params) {
    cursorHidden = false;
    buffer.scrollTop = 0;
    buffer.scrollBottom = service.rows - 1;
    attributes = Attributes();
    modes = Modes();
    charsetService.reset();
    buffer.saved = SavedCursor(y: buffer.ybase);
    return true;
  }
}
