module Input.InputHandler exposing (handlers)

{-| Which sequence runs which handler.

The original registers its handlers with the parser and lets each one decline, so that an older one is
asked. There is one handler for each sequence here.

-}

import Buffer.Charset as Charset
import Dict exposing (Dict)
import Input.CharProperties as CharProperties
import Input.Cursor as Cursor
import Input.Editing as Editing
import Input.ModeHandlers as ModeHandlers
import Input.Modes exposing (Modes)
import Input.Print as Print
import Input.Rendition as Rendition
import Input.Reports as Reports
import Input.State as State exposing (State)
import Parser.Params exposing (Param)
import Parser.Parser exposing (Handlers, identifier)


handlers : Handlers State
handlers =
    { print = Print.print
    , endRun = \state -> { state | preceding = CharProperties.none }
    , execute = Dict.fromList executeHandlers
    , csi = byIdentifier csiHandlers
    , esc = byIdentifier (escHandlers ++ charsetHandlers)
    , osc = Dict.fromList oscHandlers
    , dcs = byIdentifier [ ( "$q", Reports.requestStatusString ) ]
    }


byIdentifier : List ( String, handler ) -> Dict Int handler
byIdentifier named =
    Dict.fromList (List.map (Tuple.mapFirst identifier) named)


csiHandlers : List ( String, List Param -> State -> State )
csiHandlers =
    [ ( "@", Editing.insertChars )
    , ( " @", Editing.scrollLeft )
    , ( "A", Cursor.up )
    , ( " A", Editing.scrollRight )
    , ( "B", Cursor.down )
    , ( "C", Cursor.forward )
    , ( "D", Cursor.backward )
    , ( "E", Cursor.nextRow )
    , ( "F", Cursor.precedingRow )
    , ( "G", Cursor.charAbsolute )
    , ( "H", Cursor.position )
    , ( "I", Cursor.forwardTab )
    , ( "J", Editing.eraseInDisplay { respectProtect = False } )
    , ( "?J", Editing.eraseInDisplay { respectProtect = True } )
    , ( "K", Editing.eraseInLine { respectProtect = False } )
    , ( "?K", Editing.eraseInLine { respectProtect = True } )
    , ( "L", Editing.insertLines )
    , ( "M", Editing.deleteLines )
    , ( "P", Editing.deleteChars )
    , ( "S", Editing.scrollUp )
    , ( "T", Editing.scrollDown )
    , ( "X", Editing.eraseChars )
    , ( "Z", Cursor.backwardTab )
    , ( "`", Cursor.charAbsolute )
    , ( "a", Cursor.forward )
    , ( "b", Print.repeatPrecedingCharacter )
    , ( "c", Reports.deviceAttributesPrimary )
    , ( ">c", Reports.deviceAttributesSecondary )
    , ( "d", Cursor.lineAbsolute )
    , ( "e", Cursor.verticalRelative )
    , ( "f", Cursor.position )
    , ( "g", Cursor.tabClear )
    , ( "h", ModeHandlers.changeMode True )
    , ( "?h", ModeHandlers.setPrivate )
    , ( "l", ModeHandlers.changeMode False )
    , ( "?l", ModeHandlers.resetPrivate )
    , ( "m", Rendition.charAttributes )
    , ( "n", Reports.deviceStatus )
    , ( "?n", Reports.deviceStatusPrivate )
    , ( "!p", always ModeHandlers.softReset )
    , ( " q", ModeHandlers.setCursorStyle )
    , ( "r", Cursor.setScrollRegion )
    , ( "s", always Cursor.save )
    , ( "u", always Cursor.restore )
    , ( "'}", Editing.insertColumns )
    , ( "'~", Editing.deleteColumns )
    , ( "\"q", Editing.selectProtected )
    , ( "$p", Reports.requestMode )
    , ( "?$p", Reports.requestModePrivate )
    ]


executeHandlers : List ( Int, State -> State )
executeHandlers =
    [ ( 0x08, Cursor.backspace )
    , ( 0x09, Cursor.tab )
    , ( 0x0A, Cursor.lineFeed )
    , ( 0x0B, Cursor.lineFeed )
    , ( 0x0C, Cursor.lineFeed )
    , ( 0x0D, Cursor.carriageReturn )
    , ( 0x0E, setLevel 1 )
    , ( 0x0F, setLevel 0 )
    , ( 0x84, Cursor.index )
    , ( 0x85, Cursor.nextLine )
    , ( 0x88, Cursor.tabSet )
    ]


escHandlers : List ( String, State -> State )
escHandlers =
    [ ( "7", Cursor.save )
    , ( "8", Cursor.restore )
    , ( "D", Cursor.index )
    , ( "E", Cursor.nextLine )
    , ( "H", Cursor.tabSet )
    , ( "M", Cursor.reverseIndex )
    , ( "=", State.updateModes (setKeypad True) )
    , ( ">", State.updateModes (setKeypad False) )
    , ( "c", State.fullReset )
    , ( "n", setLevel 2 )
    , ( "o", setLevel 3 )
    , ( "|", setLevel 3 )
    , ( "}", setLevel 2 )
    , ( "~", setLevel 1 )
    , ( "%@", setLevel 0 >> designate 0 Nothing )
    , ( "%G", setLevel 0 >> designate 0 Nothing )
    , ( "#8", Editing.alignmentPattern )
    ]


setKeypad : Bool -> Modes -> Modes
setKeypad enabled modes =
    { modes | applicationKeypad = enabled }


setLevel : Int -> State -> State
setLevel level state =
    { state | charsets = Charset.setLevel level state.charsets }


designate : Int -> Maybe Charset.Charset -> State -> State
designate level charset state =
    { state | charsets = Charset.designate level charset state.charsets }


{-| An intermediate selects the slot and the final byte the character set.
-}
charsetHandlers : List ( String, State -> State )
charsetHandlers =
    let
        forSlot ( intermediate, level ) =
            List.map
                (\( finalByte, charset ) -> ( intermediate ++ finalByte, designate level charset ))
                Charset.byFinalByte
    in
    List.concatMap forSlot [ ( "(", 0 ), ( ")", 1 ), ( "*", 2 ), ( "+", 3 ), ( "-", 1 ), ( ".", 2 ) ]


oscHandlers : List ( Int, String -> State -> State )
oscHandlers =
    [ ( 0, \data state -> { state | windowTitle = data, iconName = data } )
    , ( 1, \data state -> { state | iconName = data } )
    , ( 2, \data state -> { state | windowTitle = data } )
    , ( 8, Reports.setHyperlink )
    ]
