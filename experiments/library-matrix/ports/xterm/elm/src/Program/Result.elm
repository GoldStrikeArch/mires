module Program.Result exposing (encode)

{-| The result as described in CONTRACT.md.
-}

import Buffer.CircularList as CircularList
import Buffer.Line as Line
import Buffer.Screens as Screens exposing (Active(..))
import Input.Modes exposing (CursorShape(..), MouseEncoding(..), MouseProtocol(..))
import Input.State as State exposing (State)
import Json.Encode as Encode exposing (Value)
import Program.Session exposing (Session)


encode : Bool -> ( Session, Int ) -> Value
encode detail ( session, hash ) =
    let
        { state } =
            session.terminal

        { screens } =
            state

        screen =
            State.screen state

        summary =
            [ ( "writes", Encode.int session.writes )
            , ( "bytes", Encode.int session.bytes )
            , ( "resizes", Encode.int session.resizes )
            , ( "cols", Encode.int screens.cols )
            , ( "rows", Encode.int screens.rows )
            , ( "screen", Encode.string (activeName screens.active) )
            , ( "cursor", Encode.list Encode.int [ screen.x, screen.y ] )
            , ( "base", Encode.int screen.ybase )
            , ( "lines", Encode.list Encode.int [ screens.normal.lines.length, screens.alternate.lines.length ] )
            , ( "title", Encode.string state.windowTitle )
            , ( "links", Encode.int (List.length (Screens.links screens)) )
            , ( "replies", Encode.int session.replyCount )
            , ( "hash", Encode.int hash )
            ]
    in
    Encode.object
        (if detail then
            summary
                ++ [ ( "icon", Encode.string state.iconName )
                   , ( "answers", Encode.list Encode.string (List.reverse session.replies) )
                   , ( "modes", encodeModes state )
                   , ( "text", Encode.list Encode.string (List.map Line.trimmedText (CircularList.toList screen.lines)) )
                   ]

         else
            summary
        )


encodeModes : State -> Value
encodeModes state =
    let
        { modes } =
            state
    in
    Encode.object
        [ ( "insert", Encode.bool modes.insert )
        , ( "convertEol", Encode.bool state.convertEol )
        , ( "applicationCursor", Encode.bool modes.applicationCursorKeys )
        , ( "applicationKeypad", Encode.bool modes.applicationKeypad )
        , ( "bracketedPaste", Encode.bool modes.bracketedPaste )
        , ( "origin", Encode.bool modes.origin )
        , ( "reverseWraparound", Encode.bool modes.reverseWraparound )
        , ( "sendFocus", Encode.bool modes.sendFocus )
        , ( "synchronizedOutput", Encode.bool modes.synchronizedOutput )
        , ( "wraparound", Encode.bool modes.wraparound )
        , ( "cursorHidden", Encode.bool state.cursorHidden )
        , ( "cursorBlink", Encode.bool state.cursorBlink )
        , ( "cursorShape", Encode.string (cursorShapeName modes.cursorShape) )
        , ( "cursorShapeBlink", Encode.bool modes.cursorShapeBlink )
        , ( "mouse", Encode.string (mouseProtocolName state.mouseProtocol) )
        , ( "mouseEncoding", Encode.string (mouseEncodingName state.mouseEncoding) )
        ]


activeName : Active -> String
activeName active =
    case active of
        Normal ->
            "normal"

        Alternate ->
            "alt"


cursorShapeName : CursorShape -> String
cursorShapeName shape =
    case shape of
        DefaultShape ->
            "default"

        Block ->
            "block"

        Underline ->
            "underline"

        Bar ->
            "bar"


mouseProtocolName : MouseProtocol -> String
mouseProtocolName protocol =
    case protocol of
        NoMouse ->
            "NONE"

        X10 ->
            "X10"

        Vt200 ->
            "VT200"

        Drag ->
            "DRAG"

        Any ->
            "ANY"


mouseEncodingName : MouseEncoding -> String
mouseEncodingName encoding =
    case encoding of
        DefaultEncoding ->
            "DEFAULT"

        Sgr ->
            "SGR"

        SgrPixels ->
            "SGR_PIXELS"
