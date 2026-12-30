port module Main exposing (main)

{-| Zod 4.6.7's core parsing, doing what libraries/zod/program.mjs does.

Elm defers URL parsing and regular expressions outside elm/regex to the host.
Resolve these in bounded batches, then digest the outputs in input order.
-}

import Build
import Dict
import Digest
import Facts
import Host exposing (Answers, Query)
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode
import Parse
import Pattern
import Payload exposing (Event(..), Payload)
import Platform
import Report
import Schema exposing (Definitions, Schema)
import Value exposing (Value)


port request : (Value -> msg) -> Sub msg


port compile : List ( String, String ) -> Cmd msg


port compiled : (Maybe String -> msg) -> Sub msg


port ask : List ( Maybe ( String, String ), String ) -> Cmd msg


port answered : (List ( Bool, String ) -> msg) -> Sub msg


port response : Value -> Cmd msg


type Msg
    = Requested Value
    | Compiled (Maybe String)
    | Answered (List ( Bool, String ))


type Model
    = Idle
    | Preparing Job Totals
    | Testing Batch


type alias Job =
    { undefined : Value
    , schema : Schema
    , definitions : Definitions
    , values : List Value
    , rounds : Int
    , detail : Bool
    }


type alias Totals =
    { valid : Int, invalid : Int, issues : Int, data : Int, errors : Int, results : List Value }


type alias Batch =
    { job : Job
    , totals : Totals
    , rest : List Value
    , parsed : List ( Value, Payload )
    , answers : Answers
    , asked : List Query
    }


main : Program () Model Msg
main =
    Platform.worker
        { init = \_ -> ( Idle, Cmd.none )
        , update = update
        , subscriptions = \_ -> Sub.batch [ request Requested, compiled Compiled, answered Answered ]
        }


update : Msg -> Model -> ( Model, Cmd Msg )
update msg waiting =
    case ( msg, waiting ) of
        ( Requested envelope, Idle ) ->
            case Decode.decodeValue jobDecoder envelope of
                Ok ( job, salt ) ->
                    let
                        seed =
                            Digest.mix salt -2128831035

                        totals =
                            { valid = 0, invalid = 0, issues = 0, data = seed, errors = seed, results = [] }

                        patterns =
                            List.concatMap Pattern.hostPatterns (job.schema :: Dict.values job.definitions)
                    in
                    if List.isEmpty patterns then
                        start job totals

                    else
                        ( Preparing job totals, compile patterns )

                Err error ->
                    ( Idle, respond "error" (Encode.string (Decode.errorToString error)) )

        ( Compiled Nothing, Preparing job totals ) ->
            start job totals

        ( Compiled (Just message), Preparing _ _ ) ->
            ( Idle, respond "error" (Encode.string message) )

        ( Answered replies, Testing batch ) ->
            let
                answers =
                    List.map2 Tuple.pair batch.asked replies |> List.foldl Host.answer batch.answers
            in
            advance { batch | answers = answers, parsed = List.map (reparse batch.job answers) batch.parsed }

        _ ->
            ( Idle, respond "error" (Encode.string "Unexpected host reply") )


respond : String -> Value -> Cmd Msg
respond key value =
    response (Encode.object [ ( key, value ) ])


jobDecoder : Decoder ( Job, Int )
jobDecoder =
    let
        option key default decoder =
            Decode.maybe (Decode.field key decoder) |> Decode.map (Maybe.withDefault default)

        make undefined definitions schema values =
            { undefined = undefined
            , schema = Facts.resolve definitions schema
            , definitions = Dict.map (\_ -> Facts.resolve definitions) definitions
            , values = values
            , rounds = 1
            , detail = False
            }

        withOptions job =
            Decode.map3 (\rounds detail salt -> ( { job | rounds = rounds, detail = detail }, salt ))
                (option "repeat" 1 Decode.int)
                (option "detail" False Decode.bool)
                (option "salt" 0 Decode.int)

        input undefined =
            Decode.map3 (make undefined)
                (Decode.oneOf [ Decode.field "defs" Build.definitions, withoutField "defs" (Decode.succeed Dict.empty) ])
                (Decode.field "schema" Build.schema)
                (Decode.field "values" (Decode.list Decode.value))
                |> Decode.andThen withOptions
    in
    Decode.field "undefined" Decode.value |> Decode.andThen (input >> Decode.field "input")


{-| Keeps a field that does not decode from passing for an absent one.
-}
withoutField : String -> Decoder a -> Decoder a
withoutField key decoder =
    Decode.maybe (Decode.field key Decode.value)
        |> Decode.andThen
            (\field ->
                if field == Nothing then
                    decoder

                else
                    Decode.fail ("invalid " ++ key)
            )


start : Job -> Totals -> ( Model, Cmd Msg )
start job totals =
    if job.rounds < 1 || List.isEmpty job.values then
        ( Idle, respond "ok" (encodeTotals job totals) )

    else
        advance { job = job, totals = totals, rest = job.values, parsed = [], answers = Host.empty, asked = [] }


parseWith : Job -> Answers -> Value -> Payload
parseWith job answers =
    Parse.safeParse { undefined = job.undefined, definitions = job.definitions, answers = answers } job.schema


{-| A host call for every value would serialize the parser across the port.
Bound the number of live payloads independently of the length of the input.
-}
batchSize : Int
batchSize =
    256


advance : Batch -> ( Model, Cmd Msg )
advance batch =
    let
        events =
            List.concatMap (Tuple.second >> .events) batch.parsed
    in
    case List.filterMap question events of
        [] ->
            case events of
                (Thrown error) :: _ ->
                    ( Idle, respond "error" (Encode.string error) )

                _ ->
                    let
                        job =
                            batch.job

                        totals =
                            List.foldl (count job) batch.totals batch.parsed

                        next =
                            if List.isEmpty batch.rest then
                                { job | rounds = job.rounds - 1 }

                            else
                                job

                        rest =
                            if List.isEmpty batch.rest then
                                job.values

                            else
                                batch.rest

                        parse value =
                            ( value, parseWith next Host.empty value )
                    in
                    if next.rounds < 1 then
                        ( Idle, respond "ok" (encodeTotals job totals) )

                    else
                        advance
                            { job = next
                            , totals = totals
                            , rest = List.drop batchSize rest
                            , parsed = List.map parse (List.take batchSize rest)
                            , answers = Host.empty
                            , asked = []
                            }

        asked ->
            ( Testing { batch | asked = asked }, ask (List.map Host.request asked) )


question : Event -> Maybe Query
question event =
    case event of
        Asked query ->
            Just query

        Thrown _ ->
            Nothing


{-| Speculative successes need another parse only when a check failed.
-}
reparse : Job -> Answers -> ( Value, Payload ) -> ( Value, Payload )
reparse job answers ( value, payload ) =
    let
        passed query =
            Host.lookup query answers |> Maybe.map Tuple.first |> Maybe.withDefault False
    in
    if List.all passed (List.filterMap question payload.events) then
        ( value, { payload | events = List.filter (\event -> question event == Nothing) payload.events } )

    else
        ( value, parseWith job answers value )


count : Job -> ( Value, Payload ) -> Totals -> Totals
count job ( _, payload ) totals =
    let
        withResult result =
            if job.detail then
                result () :: totals.results

            else
                totals.results
    in
    if List.isEmpty payload.issues then
        { totals
            | valid = totals.valid + 1
            , data = Digest.value job.undefined payload.value totals.data
            , results = withResult (\_ -> Report.success payload.value)
        }

    else
        let
            issues =
                Payload.finish job.undefined payload
        in
        { totals
            | invalid = totals.invalid + 1
            , issues = totals.issues + List.length issues
            , errors = Digest.issues issues totals.errors
            , results = withResult (\_ -> Report.failure job.undefined issues)
        }


encodeTotals : Job -> Totals -> Value
encodeTotals job totals =
    Encode.object
        ([ ( "valid", Encode.int totals.valid )
         , ( "invalid", Encode.int totals.invalid )
         , ( "issues", Encode.int totals.issues )
         , ( "data", Encode.int totals.data )
         , ( "errors", Encode.int totals.errors )
         ]
            ++ (if job.detail then
                    [ ( "results", Encode.list identity (List.reverse totals.results) ) ]

                else
                    []
               )
        )
