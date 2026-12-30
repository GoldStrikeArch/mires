module Parser.Parser exposing (Handlers, Parser, identifier, make, parse)

{-| The state machine for escape sequences.
-}

import Bitwise
import Dict exposing (Dict)
import Parser.Params as Params exposing (Params)
import Parser.TransitionTable as TransitionTable exposing (Action(..), State(..), nonAsciiPrintable)


{-| What to do on a sequence, by its identifier. `print` gets runs of printable characters; `endRun` is
called after everything else, since what follows cannot combine with a character before it.
-}
type alias Handlers state =
    { print : List Int -> state -> state
    , endRun : state -> state
    , execute : Dict Int (state -> state)
    , csi : Dict Int (List Params.Param -> state -> state)
    , esc : Dict Int (state -> state)
    , osc : Dict Int (String -> state -> state)
    , dcs : Dict Int (String -> state -> state)
    }


type alias Parser =
    { state : State
    , params : Params
    , collect : Int
    , string : StringParser
    }


{-| An OSC or DCS string that is being read.
-}
type StringParser
    = NoString
    | OscId Int
    | Osc Int Payload
    | Dcs Int Payload
    | Aborted


{-| Too long ones are dropped.
-}
type Payload
    = Payload String
    | TooLong


payloadLimit : Int
payloadLimit =
    10000000


make : Parser
make =
    { state = Ground
    , params = Params.default
    , collect = 0
    , string = NoString
    }


{-| Prefix, intermediates and final byte of a sequence, one byte each.
-}
identifier : String -> Int
identifier id =
    String.foldl (\char -> appendByte (Char.toCode char)) 0 id


appendByte : Int -> Int -> Int
appendByte byte bytes =
    Bitwise.or byte (Bitwise.shiftLeftBy 8 bytes)


parse : Handlers state -> List Int -> Parser -> state -> ( Parser, state )
parse handlers data parser state =
    case data of
        [] ->
            ( parser, state )

        code :: rest ->
            let
                { action, next } =
                    TransitionTable.lookup parser.state code
            in
            case action of
                Print ->
                    let
                        ( run, others ) =
                            takeRun isPrintable data []
                    in
                    parse handlers others { parser | state = next } (handlers.print run state)

                Execute ->
                    parse handlers
                        rest
                        { parser | state = next }
                        (handlers.endRun (runHandler handlers.execute code state))

                Ignore ->
                    parse handlers rest { parser | state = next } state

                Error ->
                    parse handlers rest { parser | state = next } state

                CsiDispatch ->
                    parse handlers
                        rest
                        { parser | state = next }
                        (handlers.endRun (dispatchCsi handlers (collected code parser) parser.params state))

                Param ->
                    parse handlers rest { parser | state = next, params = addToParams code parser.params } state

                Collect ->
                    parse handlers rest { parser | state = next, collect = collected code parser } state

                EscDispatch ->
                    parse handlers
                        rest
                        { parser | state = next }
                        (handlers.endRun (runHandler handlers.esc (collected code parser) state))

                Clear ->
                    parse handlers rest (clear next parser) state

                DcsHook ->
                    parse handlers
                        rest
                        { parser | state = next, string = Dcs (collected code parser) (Payload "") }
                        state

                DcsPut ->
                    let
                        ( run, others ) =
                            takeRun continuesDcs data []
                    in
                    parse handlers others { parser | state = next, string = putString run parser.string } state

                DcsUnhook ->
                    parse handlers
                        rest
                        (clear (stateAfterString code next) parser)
                        (handlers.endRun (finishString handlers code parser.string state))

                OscStart ->
                    parse handlers rest { parser | state = next, string = OscId -1 } state

                OscPut ->
                    let
                        ( run, others ) =
                            takeRun continuesOsc data []
                    in
                    parse handlers others { parser | state = next, string = putString run parser.string } state

                OscEnd ->
                    parse handlers
                        rest
                        (clear (stateAfterString code next) parser)
                        (handlers.endRun (finishString handlers code parser.string state))


clear : State -> Parser -> Parser
clear next parser =
    { state = next, params = Params.default, collect = 0, string = parser.string }


collected : Int -> Parser -> Int
collected code parser =
    appendByte code parser.collect


{-| Unknown sequences are ignored.
-}
runHandler : Dict Int (state -> state) -> Int -> state -> state
runHandler handlers id state =
    case Dict.get id handlers of
        Just handler ->
            handler state

        Nothing ->
            state


dispatchCsi : Handlers state -> Int -> Params -> state -> state
dispatchCsi handlers id params state =
    case Dict.get id handlers.csi of
        Just handler ->
            handler (Params.toList params) state

        Nothing ->
            state


addToParams : Int -> Params -> Params
addToParams code params =
    case code of
        0x3A ->
            Params.addSubParam params

        0x3B ->
            Params.addParam params

        _ ->
            Params.addDigit (code - 0x30) params



-- RUNS


{-| Splits off a run of characters.
-}
takeRun : (Int -> Bool) -> List Int -> List Int -> ( List Int, List Int )
takeRun continues data run =
    case data of
        code :: rest ->
            if continues code then
                takeRun continues rest (code :: run)

            else
                ( List.reverse run, data )

        [] ->
            ( List.reverse run, data )


isC1 : Int -> Bool
isC1 code =
    code >= 0x80 && code < nonAsciiPrintable


isPrintable : Int -> Bool
isPrintable code =
    code >= 0x20 && (code <= 0x7E || code >= nonAsciiPrintable)


continuesOsc : Int -> Bool
continuesOsc code =
    code >= 0x20 && not (isC1 code)


continuesDcs : Int -> Bool
continuesDcs code =
    not (isCancel code || code == escape || isC1 code)


escape : Int
escape =
    0x1B


{-| CAN and SUB.
-}
isCancel : Int -> Bool
isCancel code =
    code == 0x18 || code == 0x1A



-- STRINGS


{-| The first byte of ST starts a new sequence by itself.
-}
stateAfterString : Int -> State -> State
stateAfterString code next =
    if code == escape then
        Escape

    else
        next


putString : List Int -> StringParser -> StringParser
putString codes string =
    case string of
        OscId id ->
            putOscId id codes

        Osc id payload ->
            Osc id (addToPayload codes payload)

        Dcs id payload ->
            Dcs id (addToPayload codes payload)

        NoString ->
            string

        Aborted ->
            string


{-| Reads `id ;`. The id is -1 before its first digit.
-}
putOscId : Int -> List Int -> StringParser
putOscId id codes =
    case codes of
        [] ->
            OscId id

        0x3B :: rest ->
            Osc id (addToPayload rest (Payload ""))

        code :: rest ->
            if code >= 0x30 && code <= 0x39 then
                putOscId (Params.appendDigit (code - 0x30) (max id 0)) rest

            else
                Aborted


addToPayload : List Int -> Payload -> Payload
addToPayload codes payload =
    case payload of
        Payload text ->
            let
                longer =
                    text ++ String.fromList (List.map Char.fromCode codes)
            in
            if String.length longer > payloadLimit then
                TooLong

            else
                Payload longer

        TooLong ->
            TooLong


{-| Runs the handler if the string ended well.
-}
finishString : Handlers state -> Int -> StringParser -> state -> state
finishString handlers code string state =
    if isCancel code then
        state

    else
        case string of
            OscId id ->
                runStringHandler handlers.osc id (Payload "") state

            Osc id payload ->
                runStringHandler handlers.osc id payload state

            Dcs id payload ->
                runStringHandler handlers.dcs id payload state

            NoString ->
                state

            Aborted ->
                state


runStringHandler : Dict Int (String -> state -> state) -> Int -> Payload -> state -> state
runStringHandler handlers id payload state =
    case ( payload, Dict.get id handlers ) of
        ( Payload text, Just handler ) ->
            handler text state

        _ ->
            state
