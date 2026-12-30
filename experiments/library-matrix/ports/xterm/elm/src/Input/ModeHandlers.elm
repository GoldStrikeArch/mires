module Input.ModeHandlers exposing (changeMode, resetPrivate, setCursorStyle, setPrivate, softReset)

{-| Setting and resetting modes.
-}

import Buffer.Attributes as Attributes
import Buffer.Charset as Charset
import Buffer.Screens as Screens exposing (Active(..))
import Input.Cursor as Cursor
import Input.Modes as Modes exposing (CursorShape(..), MouseEncoding(..), MouseProtocol(..))
import Input.State as State exposing (State)
import Parser.Params as Params exposing (Param)


forEach : (Int -> State -> State) -> List Param -> State -> State
forEach change params state =
    List.foldl (\param -> change param.value) state params


{-| SM and RM.
-}
changeMode : Bool -> List Param -> State -> State
changeMode enabled =
    forEach
        (\mode state ->
            case mode of
                4 ->
                    State.updateModes (\modes -> { modes | insert = enabled }) state

                20 ->
                    { state | convertEol = enabled }

                _ ->
                    state
        )


{-| Modes that are just on or off.
-}
switch : Bool -> Int -> State -> State
switch enabled mode state =
    case mode of
        1 ->
            State.updateModes (\modes -> { modes | applicationCursorKeys = enabled }) state

        7 ->
            State.updateModes (\modes -> { modes | wraparound = enabled }) state

        12 ->
            { state | cursorBlink = enabled }

        25 ->
            { state | cursorHidden = not enabled }

        45 ->
            State.updateModes (\modes -> { modes | reverseWraparound = enabled }) state

        66 ->
            State.updateModes (\modes -> { modes | applicationKeypad = enabled }) state

        1004 ->
            State.updateModes (\modes -> { modes | sendFocus = enabled }) state

        2004 ->
            State.updateModes (\modes -> { modes | bracketedPaste = enabled }) state

        2026 ->
            State.updateModes (\modes -> { modes | synchronizedOutput = enabled }) state

        _ ->
            state


setOrigin : Bool -> State -> State
setOrigin enabled =
    State.updateModes (\modes -> { modes | origin = enabled }) >> State.setCursor 0 0


{-| DECSET.
-}
setPrivate : List Param -> State -> State
setPrivate =
    forEach
        (\mode state ->
            case mode of
                2 ->
                    { state | charsets = List.foldl (\level -> Charset.designate level Nothing) state.charsets (List.range 0 3) }

                6 ->
                    setOrigin True state

                9 ->
                    { state | mouseProtocol = X10 }

                1000 ->
                    { state | mouseProtocol = Vt200 }

                1002 ->
                    { state | mouseProtocol = Drag }

                1003 ->
                    { state | mouseProtocol = Any }

                1006 ->
                    { state | mouseEncoding = Sgr }

                1016 ->
                    { state | mouseEncoding = SgrPixels }

                1048 ->
                    Cursor.save state

                47 ->
                    activateAlternate state

                1047 ->
                    activateAlternate state

                1049 ->
                    activateAlternate (Cursor.save state)

                _ ->
                    switch True mode state
        )


activateAlternate : State -> State
activateAlternate state =
    if state.screens.active == Normal then
        { state | screens = Screens.activateAlternate (State.eraseAttributes state) state.screens }
            |> State.markScrollRegion

    else
        state


{-| DECRST.
-}
resetPrivate : List Param -> State -> State
resetPrivate =
    forEach
        (\mode state ->
            case mode of
                6 ->
                    setOrigin False state

                9 ->
                    { state | mouseProtocol = NoMouse }

                1000 ->
                    { state | mouseProtocol = NoMouse }

                1002 ->
                    { state | mouseProtocol = NoMouse }

                1003 ->
                    { state | mouseProtocol = NoMouse }

                1006 ->
                    { state | mouseEncoding = DefaultEncoding }

                1016 ->
                    { state | mouseEncoding = DefaultEncoding }

                1048 ->
                    Cursor.restore state

                47 ->
                    activateNormal state

                1047 ->
                    activateNormal state

                1049 ->
                    Cursor.restore (activateNormal state)

                _ ->
                    switch False mode state
        )


activateNormal : State -> State
activateNormal state =
    if state.screens.active == Alternate then
        { state | screens = Screens.activateNormal state.screens }
            |> State.markScrollRegion

    else
        state


{-| DECSCUSR.
-}
setCursorStyle : List Param -> State -> State
setCursorStyle params =
    let
        style =
            Params.value params

        shape previous =
            case (style + 1) // 2 of
                0 ->
                    DefaultShape

                1 ->
                    Block

                2 ->
                    Underline

                3 ->
                    Bar

                _ ->
                    previous
    in
    State.updateModes
        (\modes -> { modes | cursorShape = shape modes.cursorShape, cursorShapeBlink = modBy 2 style == 1 })


{-| DECSTR.
-}
softReset : State -> State
softReset state =
    let
        resetScreen screen =
            { screen
                | scrollTop = 0
                , scrollBottom = state.screens.rows - 1
                , saved = { x = 0, y = screen.ybase, fg = 0, bg = 0, charset = Nothing }
            }
    in
    { state
        | cursorHidden = False
        , attributes = Attributes.default
        , modes = Modes.default
        , charsets = Charset.default
    }
        |> State.updateScreen resetScreen
