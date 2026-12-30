module Terminal exposing (Terminal, make, resize, writeBytes, writeUnits)

{-| The terminal core: bytes in, a grid of cells out.
-}

import Buffer.Screen exposing (Options)
import Buffer.Screens as Screens
import Input.InputHandler as InputHandler
import Input.State as State exposing (State)
import Input.Utf16 as Utf16
import Input.Utf8 as Utf8
import Parser.Parser as Parser exposing (Parser)


type alias Terminal =
    { state : State
    , parser : Parser
    , utf8 : Utf8.Decoder
    , utf16 : Utf16.Decoder
    }


type alias Size =
    { cols : Int
    , rows : Int
    }


atLeastMinimum : Size -> Size
atLeastMinimum { cols, rows } =
    { cols = max cols 2, rows = max rows 1 }


make : Options -> Size -> Terminal
make options size =
    { state = State.make options (atLeastMinimum size)
    , parser = Parser.make
    , utf8 = Utf8.start
    , utf16 = Utf16.start
    }


{-| Writes a chunk of UTF-8.
-}
writeBytes : List Int -> Terminal -> Terminal
writeBytes bytes terminal =
    let
        ( codePoints, utf8 ) =
            Utf8.decode terminal.utf8 bytes
    in
    parse codePoints { terminal | utf8 = utf8 }


{-| Writes a chunk of UTF-16 code units.
-}
writeUnits : List Int -> Terminal -> Terminal
writeUnits units terminal =
    let
        ( codePoints, utf16 ) =
            Utf16.decode terminal.utf16 units
    in
    parse codePoints { terminal | utf16 = utf16 }


parse : List Int -> Terminal -> Terminal
parse codePoints terminal =
    let
        ( parser, state ) =
            Parser.parse InputHandler.handlers codePoints terminal.parser (State.clearDirtyRows terminal.state)
    in
    { terminal | parser = parser, state = state }


resize : Size -> Terminal -> Terminal
resize size terminal =
    let
        { state } =
            terminal
    in
    if size.cols == state.screens.cols && size.rows == state.screens.rows then
        terminal

    else
        { terminal | state = { state | screens = Screens.resize (atLeastMinimum size) state.screens } }
