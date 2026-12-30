module Input.Modes exposing (CursorShape(..), Modes, MouseEncoding(..), MouseProtocol(..), default)

{-| The modes that DECSTR and RIS reset, and the types of the other ones.
-}


type alias Modes =
    { insert : Bool
    , applicationCursorKeys : Bool
    , applicationKeypad : Bool
    , bracketedPaste : Bool
    , origin : Bool
    , reverseWraparound : Bool
    , sendFocus : Bool
    , synchronizedOutput : Bool
    , wraparound : Bool
    , cursorShape : CursorShape
    , cursorShapeBlink : Bool
    }


{-| Mouse tracking protocols, by the events they report.
-}
type MouseProtocol
    = NoMouse
    | X10
    | Vt200
    | Drag
    | Any


type MouseEncoding
    = DefaultEncoding
    | Sgr
    | SgrPixels


type CursorShape
    = DefaultShape
    | Block
    | Underline
    | Bar


default : Modes
default =
    { insert = False
    , applicationCursorKeys = False
    , applicationKeypad = False
    , bracketedPaste = False
    , origin = False
    , reverseWraparound = False
    , sendFocus = False
    , synchronizedOutput = False
    , wraparound = True
    , cursorShape = DefaultShape
    , cursorShapeBlink = False
    }
