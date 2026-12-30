/// Mouse tracking protocols, by the events they report.
enum MouseProtocol {
  none('NONE'),
  x10('X10'),
  vt200('VT200'),
  drag('DRAG'),
  any('ANY');

  const MouseProtocol(this.label);

  final String label;
}

enum MouseEncoding {
  standard('DEFAULT'),
  sgr('SGR'),
  sgrPixels('SGR_PIXELS');

  const MouseEncoding(this.label);

  final String label;
}

enum CursorShape { block, underline, bar }

/// The modes that DECSTR and RIS reset.
class Modes {
  bool insert = false;
  bool applicationCursorKeys = false;
  bool applicationKeypad = false;
  bool bracketedPaste = false;
  bool origin = false;
  bool reverseWraparound = false;
  bool sendFocus = false;
  bool synchronizedOutput = false;
  bool wraparound = true;
  CursorShape? cursorShape;
  bool cursorShapeBlink = false;
}
