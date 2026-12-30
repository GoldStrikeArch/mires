module Input.Reports exposing
    ( deviceAttributesPrimary
    , deviceAttributesSecondary
    , deviceStatus
    , deviceStatusPrivate
    , requestMode
    , requestModePrivate
    , requestStatusString
    , setHyperlink
    )

{-| Titles, links and answers to queries.
-}

import Buffer.Attributes as Attributes
import Buffer.Screens as Screens exposing (Active(..))
import Input.Modes exposing (MouseEncoding(..), MouseProtocol(..))
import Input.State as State exposing (State)
import Parser.Params as Params exposing (Param)


{-| Control Sequence Introducer.
-}
csi : String
csi =
    "\u{001B}["


deviceAttributesPrimary : List Param -> State -> State
deviceAttributesPrimary params state =
    if Params.value params == 0 then
        State.reply (csi ++ "?1;2c") state

    else
        state


deviceAttributesSecondary : List Param -> State -> State
deviceAttributesSecondary params state =
    if Params.value params == 0 then
        State.reply (csi ++ ">0;276;0c") state

    else
        state


cursorPosition : State -> String
cursorPosition state =
    let
        { x, y } =
            State.screen state
    in
    String.fromInt (y + 1) ++ ";" ++ String.fromInt (x + 1)


deviceStatus : List Param -> State -> State
deviceStatus params state =
    case Params.value params of
        5 ->
            State.reply (csi ++ "0n") state

        6 ->
            State.reply (csi ++ cursorPosition state ++ "R") state

        _ ->
            state


deviceStatusPrivate : List Param -> State -> State
deviceStatusPrivate params state =
    if Params.value params == 6 then
        State.reply (csi ++ "?" ++ cursorPosition state ++ "R") state

    else
        state



-- MODES


{-| What DECRQM answers for a mode.
-}
type ModeState
    = NotRecognized
    | IsSet
    | IsReset
    | PermanentlySet
    | PermanentlyReset


stateCode : ModeState -> String
stateCode modeState =
    case modeState of
        NotRecognized ->
            "0"

        IsSet ->
            "1"

        IsReset ->
            "2"

        PermanentlySet ->
            "3"

        PermanentlyReset ->
            "4"


stateOf : Bool -> ModeState
stateOf value =
    if value then
        IsSet

    else
        IsReset


answerMode : String -> Int -> ModeState -> State -> State
answerMode prefix mode modeState =
    State.reply (csi ++ prefix ++ String.fromInt mode ++ ";" ++ stateCode modeState ++ "$y")


requestMode : List Param -> State -> State
requestMode params state =
    let
        mode =
            Params.value params

        modeState =
            case mode of
                2 ->
                    PermanentlyReset

                4 ->
                    stateOf state.modes.insert

                12 ->
                    PermanentlySet

                20 ->
                    stateOf state.convertEol

                _ ->
                    NotRecognized
    in
    answerMode "" mode modeState state


requestModePrivate : List Param -> State -> State
requestModePrivate params state =
    let
        mode =
            Params.value params
    in
    answerMode "?" mode (privateModeState mode state) state


privateModeState : Int -> State -> ModeState
privateModeState mode { modes, mouseProtocol, mouseEncoding, cursorBlink, cursorHidden, screens } =
    case mode of
        1 ->
            stateOf modes.applicationCursorKeys

        6 ->
            stateOf modes.origin

        7 ->
            stateOf modes.wraparound

        8 ->
            PermanentlySet

        9 ->
            stateOf (mouseProtocol == X10)

        12 ->
            stateOf cursorBlink

        25 ->
            stateOf (not cursorHidden)

        45 ->
            stateOf modes.reverseWraparound

        47 ->
            stateOf (screens.active == Alternate)

        66 ->
            stateOf modes.applicationKeypad

        67 ->
            PermanentlyReset

        1000 ->
            stateOf (mouseProtocol == Vt200)

        1002 ->
            stateOf (mouseProtocol == Drag)

        1003 ->
            stateOf (mouseProtocol == Any)

        1004 ->
            stateOf modes.sendFocus

        1005 ->
            PermanentlyReset

        1006 ->
            stateOf (mouseEncoding == Sgr)

        1015 ->
            PermanentlyReset

        1016 ->
            stateOf (mouseEncoding == SgrPixels)

        1047 ->
            stateOf (screens.active == Alternate)

        1048 ->
            IsSet

        1049 ->
            stateOf (screens.active == Alternate)

        2004 ->
            stateOf modes.bracketedPaste

        2026 ->
            stateOf modes.synchronizedOutput

        _ ->
            NotRecognized



-- STRINGS


{-| DECRQSS.
-}
requestStatusString : String -> State -> State
requestStatusString request state =
    let
        { scrollTop, scrollBottom } =
            State.screen state

        status =
            case request of
                "\"q" ->
                    if Attributes.isProtected state.attributes then
                        "P1$r1\"q"

                    else
                        "P1$r0\"q"

                "\"p" ->
                    "P1$r61;1\"p"

                "r" ->
                    "P1$r" ++ String.fromInt (scrollTop + 1) ++ ";" ++ String.fromInt (scrollBottom + 1) ++ "r"

                "m" ->
                    "P1$r0m"

                " q" ->
                    -- The style option is a block, 2, or 1 if it blinks.
                    if state.cursorBlink then
                        "P1$r1 q"

                    else
                        "P1$r2 q"

                _ ->
                    "P0$r"
    in
    State.reply ("\u{001B}" ++ status ++ "\u{001B}\\") state


setUrlId : Int -> State -> State
setUrlId id =
    State.updateAttributes (Attributes.updateExtended (\extended -> { extended | urlId = id }))


{-| OSC 8: `params;uri` opens a link and `;` closes it.
-}
setHyperlink : String -> State -> State
setHyperlink data state =
    case String.indexes ";" data of
        [] ->
            state

        separator :: _ ->
            let
                params =
                    String.trim (String.left separator data)

                uri =
                    String.dropLeft (separator + 1) data
            in
            if uri /= "" then
                openHyperlink params uri state

            else if params == "" then
                setUrlId 0 state

            else
                state


openHyperlink : String -> String -> State -> State
openHyperlink params uri state =
    let
        name =
            String.split ":" params
                |> List.filter (String.startsWith "id=")
                |> List.head
                |> Maybe.map (String.dropLeft 3)
                |> Maybe.andThen
                    (\given ->
                        if given == "" then
                            Nothing

                        else
                            Just given
                    )

        ( id, screens ) =
            Screens.registerLink name uri state.screens
    in
    setUrlId id { state | screens = screens }
