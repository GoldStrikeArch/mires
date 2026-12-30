module Parser.TransitionTable exposing (Action(..), State(..), Transition, lookup, nonAsciiPrintable)

{-| The transition table, after <https://vt100.net/emu/dec_ansi_parser>
-}

import Array exposing (Array)


type State
    = Ground
    | Escape
    | EscapeIntermediate
    | CsiEntry
    | CsiParam
    | CsiIntermediate
    | CsiIgnore
    | SosPmApcString
    | OscString
    | DcsEntry
    | DcsParam
    | DcsIgnore
    | DcsIntermediate
    | DcsPassthrough


states : List State
states =
    [ Ground
    , Escape
    , EscapeIntermediate
    , CsiEntry
    , CsiParam
    , CsiIntermediate
    , CsiIgnore
    , SosPmApcString
    , OscString
    , DcsEntry
    , DcsParam
    , DcsIgnore
    , DcsIntermediate
    , DcsPassthrough
    ]


row : State -> Int
row state =
    case state of
        Ground ->
            0

        Escape ->
            1

        EscapeIntermediate ->
            2

        CsiEntry ->
            3

        CsiParam ->
            4

        CsiIntermediate ->
            5

        CsiIgnore ->
            6

        SosPmApcString ->
            7

        OscString ->
            8

        DcsEntry ->
            9

        DcsParam ->
            10

        DcsIgnore ->
            11

        DcsIntermediate ->
            12

        DcsPassthrough ->
            13


type Action
    = Ignore
    | Error
    | Print
    | Execute
    | OscStart
    | OscPut
    | OscEnd
    | CsiDispatch
    | Param
    | Collect
    | EscDispatch
    | Clear
    | DcsHook
    | DcsPut
    | DcsUnhook


type alias Transition =
    { action : Action
    , next : State
    }


{-| Stands for every printable character outside of ASCII.
-}
nonAsciiPrintable : Int
nonAsciiPrintable =
    0xA0


rowLength : Int
rowLength =
    nonAsciiPrintable + 1


lookup : State -> Int -> Transition
lookup state code =
    Array.get (row state * rowLength + min code nonAsciiPrintable) table
        |> Maybe.withDefault error


error : Transition
error =
    { action = Error, next = Ground }


{-| A transition for every character up to `nonAsciiPrintable` in every state.
-}
table : Array Transition
table =
    List.foldl addRule (Array.repeat (List.length states * rowLength) error) rules


type alias Rule =
    { codes : List Int
    , state : State
    , transition : Transition
    }


on : List Int -> State -> Action -> State -> Rule
on codes state action next =
    { codes = codes, state = state, transition = { action = action, next = next } }


addRule : Rule -> Array Transition -> Array Transition
addRule { codes, state, transition } transitions =
    List.foldl (\code -> Array.set (row state * rowLength + code) transition) transitions codes


printables : List Int
printables =
    List.range 0x20 0x7E


digits : List Int
digits =
    List.range 0x30 0x3B


prefixes : List Int
prefixes =
    List.range 0x3C 0x3F


intermediates : List Int
intermediates =
    List.range 0x20 0x2F


finals : List Int
finals =
    List.range 0x40 0x7E


executables : List Int
executables =
    List.range 0x00 0x17 ++ [ 0x19 ] ++ List.range 0x1C 0x1F


{-| Later rules replace earlier ones.
-}
rules : List Rule
rules =
    on printables Ground Print Ground :: List.concatMap anywhere states ++ stateRules


{-| Characters that mean the same in every state.
-}
anywhere : State -> List Rule
anywhere state =
    [ on [ 0x18, 0x1A, 0x99, 0x9A ] state Execute Ground
    , on (List.range 0x80 0x8F) state Execute Ground
    , on (List.range 0x90 0x97) state Execute Ground
    , on [ 0x9C ] state Ignore Ground
    , on [ 0x1B ] state Clear Escape
    , on [ 0x9D ] state OscStart OscString
    , on [ 0x98, 0x9E, 0x9F ] state Ignore SosPmApcString
    , on [ 0x9B ] state Clear CsiEntry
    , on [ 0x90 ] state Clear DcsEntry
    ]


stateRules : List Rule
stateRules =
    [ -- Executables and DEL.
      on executables Ground Execute Ground
    , on executables Escape Execute Escape
    , on [ 0x7F ] Escape Ignore Escape
    , on executables OscString Ignore OscString
    , on executables CsiEntry Execute CsiEntry
    , on [ 0x7F ] CsiEntry Ignore CsiEntry
    , on executables CsiParam Execute CsiParam
    , on [ 0x7F ] CsiParam Ignore CsiParam
    , on executables CsiIgnore Execute CsiIgnore
    , on executables CsiIntermediate Execute CsiIntermediate
    , on [ 0x7F ] CsiIntermediate Ignore CsiIntermediate
    , on executables EscapeIntermediate Execute EscapeIntermediate
    , on [ 0x7F ] EscapeIntermediate Ignore EscapeIntermediate

    -- OSC.
    , on [ 0x5D ] Escape OscStart OscString
    , on printables OscString OscPut OscString
    , on [ 0x7F ] OscString OscPut OscString
    , on [ 0x9C, 0x1B, 0x18, 0x1A, 0x07 ] OscString OscEnd Ground
    , on (List.range 0x1C 0x1F) OscString Ignore OscString

    -- SOS, PM and APC do nothing.
    , on [ 0x58, 0x5E, 0x5F ] Escape Ignore SosPmApcString
    , on printables SosPmApcString Ignore SosPmApcString
    , on executables SosPmApcString Ignore SosPmApcString
    , on [ 0x9C ] SosPmApcString Ignore Ground
    , on [ 0x7F ] SosPmApcString Ignore SosPmApcString

    -- CSI.
    , on [ 0x5B ] Escape Clear CsiEntry
    , on finals CsiEntry CsiDispatch Ground
    , on digits CsiEntry Param CsiParam
    , on prefixes CsiEntry Collect CsiParam
    , on digits CsiParam Param CsiParam
    , on finals CsiParam CsiDispatch Ground
    , on prefixes CsiParam Ignore CsiIgnore
    , on (List.range 0x20 0x3F) CsiIgnore Ignore CsiIgnore
    , on [ 0x7F ] CsiIgnore Ignore CsiIgnore
    , on finals CsiIgnore Ignore Ground
    , on intermediates CsiEntry Collect CsiIntermediate
    , on intermediates CsiIntermediate Collect CsiIntermediate
    , on (List.range 0x30 0x3F) CsiIntermediate Ignore CsiIgnore
    , on finals CsiIntermediate CsiDispatch Ground
    , on intermediates CsiParam Collect CsiIntermediate

    -- ESC.
    , on intermediates Escape Collect EscapeIntermediate
    , on intermediates EscapeIntermediate Collect EscapeIntermediate
    , on (List.range 0x30 0x7E) EscapeIntermediate EscDispatch Ground
    , on (List.range 0x30 0x4F) Escape EscDispatch Ground
    , on (List.range 0x51 0x57) Escape EscDispatch Ground
    , on [ 0x59, 0x5A, 0x5C ] Escape EscDispatch Ground
    , on (List.range 0x60 0x7E) Escape EscDispatch Ground

    -- DCS.
    , on [ 0x50 ] Escape Clear DcsEntry
    , on executables DcsEntry Ignore DcsEntry
    , on [ 0x7F ] DcsEntry Ignore DcsEntry
    , on (List.range 0x1C 0x1F) DcsEntry Ignore DcsEntry
    , on intermediates DcsEntry Collect DcsIntermediate
    , on digits DcsEntry Param DcsParam
    , on prefixes DcsEntry Collect DcsParam
    , on executables DcsIgnore Ignore DcsIgnore
    , on (List.range 0x20 0x7F) DcsIgnore Ignore DcsIgnore
    , on (List.range 0x1C 0x1F) DcsIgnore Ignore DcsIgnore
    , on executables DcsParam Ignore DcsParam
    , on [ 0x7F ] DcsParam Ignore DcsParam
    , on (List.range 0x1C 0x1F) DcsParam Ignore DcsParam
    , on digits DcsParam Param DcsParam
    , on prefixes DcsParam Ignore DcsIgnore
    , on intermediates DcsParam Collect DcsIntermediate
    , on executables DcsIntermediate Ignore DcsIntermediate
    , on [ 0x7F ] DcsIntermediate Ignore DcsIntermediate
    , on (List.range 0x1C 0x1F) DcsIntermediate Ignore DcsIntermediate
    , on intermediates DcsIntermediate Collect DcsIntermediate
    , on (List.range 0x30 0x3F) DcsIntermediate Ignore DcsIgnore
    , on finals DcsIntermediate DcsHook DcsPassthrough
    , on finals DcsParam DcsHook DcsPassthrough
    , on finals DcsEntry DcsHook DcsPassthrough
    , on executables DcsPassthrough DcsPut DcsPassthrough
    , on printables DcsPassthrough DcsPut DcsPassthrough
    , on [ 0x7F ] DcsPassthrough Ignore DcsPassthrough
    , on [ 0x1B, 0x9C, 0x18, 0x1A ] DcsPassthrough DcsUnhook Ground

    -- Printable characters outside of ASCII.
    , on [ nonAsciiPrintable ] Ground Print Ground
    , on [ nonAsciiPrintable ] OscString OscPut OscString
    , on [ nonAsciiPrintable ] CsiIgnore Ignore CsiIgnore
    , on [ nonAsciiPrintable ] DcsIgnore Ignore DcsIgnore
    , on [ nonAsciiPrintable ] DcsPassthrough DcsPut DcsPassthrough
    ]
