// Mouse tracking protocols, by the events they report.
type mouseProtocol =
  | @as("NONE") NoMouse
  | @as("X10") X10
  | @as("VT200") Vt200
  | @as("DRAG") Drag
  | @as("ANY") Any

type mouseEncoding =
  | @as("DEFAULT") DefaultEncoding
  | @as("SGR") Sgr
  | @as("SGR_PIXELS") SgrPixels

type cursorShape =
  | @as("default") DefaultShape
  | @as("block") Block
  | @as("underline") Underline
  | @as("bar") Bar

// The modes that DECSTR and RIS reset.
type t = {
  mutable insert: bool,
  mutable applicationCursorKeys: bool,
  mutable applicationKeypad: bool,
  mutable bracketedPaste: bool,
  mutable origin: bool,
  mutable reverseWraparound: bool,
  mutable sendFocus: bool,
  mutable synchronizedOutput: bool,
  mutable wraparound: bool,
  mutable cursorShape: cursorShape,
  mutable cursorShapeBlink: bool,
}

let make = () => {
  insert: false,
  applicationCursorKeys: false,
  applicationKeypad: false,
  bracketedPaste: false,
  origin: false,
  reverseWraparound: false,
  sendFocus: false,
  synchronizedOutput: false,
  wraparound: true,
  cursorShape: DefaultShape,
  cursorShapeBlink: false,
}
