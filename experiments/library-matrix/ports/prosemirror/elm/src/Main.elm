port module Main exposing (main)

{-| The boundary with the JS host: an input comes in through the request port, and its output goes out through
the response port.
-}

import Array
import Collaboration exposing (Round)
import Editing exposing (Tally)
import Error
import Fragment
import Json
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Program exposing (Input, Output)
import StepJson
import Summary exposing (Difference, Summary)


port request : (Decode.Value -> msg) -> Sub msg


port response : Encode.Value -> Cmd msg


main : Program () () Decode.Value
main =
    Platform.worker
        { init = \_ -> ( (), Cmd.none )
        , update = \value model -> ( model, response (handle value) )
        , subscriptions = \_ -> request identity
        }


handle : Decode.Value -> Encode.Value
handle value =
    case Decode.decodeValue inputDecoder value of
        Ok input ->
            case Program.run input of
                Ok output ->
                    Encode.object [ ( "ok", encodeOutput input.detail output ) ]

                Err error ->
                    Encode.object [ ( "error", Encode.string (Error.message error) ) ]

        Err error ->
            Encode.object [ ( "error", Encode.string (Decode.errorToString error) ) ]


inputDecoder : Decoder Input
inputDecoder =
    let
        required name decoder =
            Decode.map2 (|>) (Decode.field name decoder)

        flag name =
            Decode.map2 (|>) (Decode.oneOf [ Decode.field name Decode.bool, Decode.succeed False ])
    in
    Decode.succeed Input
        |> required "seed" Decode.int
        |> required "salt" Decode.int
        |> required "blocks" Decode.int
        |> required "edits" Decode.int
        |> required "undo" Decode.int
        |> required "rounds" Decode.int
        |> required "burst" Decode.int
        |> required "expressions" (Decode.array Decode.string)
        |> flag "probe"
        |> flag "detail"


encodeOutput : Bool -> Output -> Encode.Value
encodeOutput detail output =
    let
        steps =
            [ output.steps.log, Array.length output.history, output.steps.done, output.steps.undone ]
    in
    Encode.object
        ([ ( "expressions", Encode.array Encode.string output.expressions )
         , ( "probes", Encode.list Encode.string output.probes )
         , ( "phases", Encode.list (Encode.list Encode.int << summaryNumbers) output.phases )
         , ( "operations", Encode.array encodeTally output.operations )
         , ( "steps", Encode.list Encode.int steps )
         , ( "differences", Encode.list encodeDifference output.differences )
         , ( "restored", Encode.list Encode.bool output.restored )
         , ( "rounds", Encode.array encodeRound output.rounds )
         , ( "hash", Encode.int output.hash )
         ]
            ++ (if detail then
                    [ ( "detail", encodeDetail output ) ]

                else
                    []
               )
        )


summaryNumbers : Summary -> List Int
summaryNumbers { size, childCount, hash, textHash } =
    [ size, childCount, hash, textHash ]


encodeTally : Tally -> Encode.Value
encodeTally { applied, idle, rejected } =
    Encode.list Encode.int [ applied, idle, rejected ]


encodeDifference : Maybe Difference -> Encode.Value
encodeDifference found =
    case found of
        Just { start, endA, endB } ->
            Encode.list Encode.int [ start, endA, endB ]

        Nothing ->
            Encode.null


encodeRound : Round -> Encode.Value
encodeRound round =
    let
        numbers =
            [ round.first, round.sent, round.second, Array.length round.rebased, round.cursor ]
                ++ summaryNumbers round.summary
    in
    Encode.list identity (List.map Encode.int numbers ++ [ Encode.bool round.equal ])


encodeDetail : Output -> Encode.Value
encodeDetail output =
    Encode.object
        [ ( "start", Json.encodeNode output.start )
        , ( "steps", Encode.array StepJson.encode output.history )
        , ( "rejections", Encode.array Encode.string output.rejections )
        , ( "edited", Json.encodeNode output.edited )
        , ( "middle", Encode.string (Fragment.nodeToString output.middle) )
        , ( "rebased", Encode.array (Encode.array StepJson.encode << .rebased) output.rounds )
        , ( "shared", Json.encodeNode output.shared )
        ]
