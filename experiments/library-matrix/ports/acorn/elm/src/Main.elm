port module Main exposing (main)

{-| acorn 8.19.2's `parse`. The entry of the port: parses every source and walks its AST.

Elm cannot try a regular expression, so between the two the host answers which of the regular expression
literals it accepts.

-}

import Array
import Ast exposing (RegExp)
import Digest
import Json.Decode as Decode exposing (Decoder)
import Json.Encode as Encode exposing (Value)
import Program exposing (Parsed)
import State exposing (Config, SyntaxError)
import Tree
import Words


port request : (Value -> msg) -> Sub msg


port tryRegExps : List (List { pattern : String, flags : String }) -> Cmd msg


port triedRegExps : (List (List Bool) -> msg) -> Sub msg


port response : Value -> Cmd msg


type Msg
    = Requested Value
    | Tried (List (List Bool))


type alias Input =
    { sources : List String, config : Config, detail : Bool }


{-| The files that wait for the host's answer.
-}
type alias Model =
    { detail : Bool, files : List ( Config, Result SyntaxError Parsed ) }


main : Program () Model Msg
main =
    Platform.worker
        { init = \_ -> ( nothing, Cmd.none )
        , update = update
        , subscriptions = \_ -> Sub.batch [ request Requested, triedRegExps Tried ]
        }


nothing : Model
nothing =
    { detail = False, files = [] }


update : Msg -> Model -> ( Model, Cmd Msg )
update msg model =
    case msg of
        Requested value ->
            case Decode.decodeValue input value of
                Ok { sources, config, detail } ->
                    let
                        files =
                            List.map (parseSource config) sources
                    in
                    ( { detail = detail, files = files }, tryRegExps (List.map (Tuple.second >> regExps) files) )

                Err error ->
                    ( nothing, response (Encode.object [ ( "error", Encode.string (Decode.errorToString error) ) ]) )

        Tried answers ->
            let
                files =
                    List.map2 (file model.detail) model.files answers
            in
            ( nothing, response (Encode.object [ ( "ok", Encode.object [ ( "files", Encode.list identity files ) ] ) ]) )


parseSource : Config -> String -> ( Config, Result SyntaxError Parsed )
parseSource options source =
    let
        config =
            { options | source = source, length = String.length source }
    in
    ( config, Program.parse config )


regExps : Result SyntaxError Parsed -> List { pattern : String, flags : String }
regExps result =
    case result of
        Ok parsed ->
            List.map (\{ pattern, flags } -> { pattern = pattern, flags = flags }) parsed.regExps

        Err _ ->
            []



-- INPUT


input : Decoder Input
input =
    Decode.map3 Input
        (Decode.field "sources" (Decode.list Decode.string))
        (Decode.map5 toConfig
            (Decode.field "ecmaVersion" Decode.int)
            (Decode.field "sourceType" Decode.string)
            (Decode.field "locations" Decode.bool)
            (Decode.field "ranges" Decode.bool)
            (Decode.field "comments" Decode.bool)
        )
        (Decode.field "detail" Decode.bool)


toConfig : Int -> String -> Bool -> Bool -> Bool -> Config
toConfig year sourceType locations ranges comments =
    let
        inModule =
            sourceType == "module"

        ecmaVersion =
            if year >= 2015 then
                year - 2009

            else
                year
    in
    { source = ""
    , length = 0
    , ecmaVersion = ecmaVersion
    , inModule = inModule
    , locations = locations
    , ranges = ranges
    , comments = comments
    , words = Words.forEdition { ecmaVersion = ecmaVersion, inModule = inModule }
    }



-- OUTPUT


file : Bool -> ( Config, Result SyntaxError Parsed ) -> List Bool -> Value
file detail ( config, result ) answers =
    case result of
        Err { message, pos, loc, raisedAt } ->
            Encode.object
                [ ( "ok", Encode.bool False )
                , ( "message", Encode.string message )
                , ( "pos", Encode.int pos )
                , ( "line", Encode.int loc.line )
                , ( "column", Encode.int loc.column )
                , ( "raisedAt", Encode.int raisedAt )
                ]

        Ok { tree, comments } ->
            let
                accepted =
                    Array.fromList answers

                isValid : RegExp -> Bool
                isValid { index } =
                    Array.get index accepted |> Maybe.withDefault False

                { nodes, counts, hash } =
                    Digest.digest config isValid tree comments

                summary =
                    [ ( "ok", Encode.bool True )
                    , ( "nodes", Encode.int nodes )
                    , ( "types", types (Array.toList counts) )
                    , ( "comments", Encode.int (List.length comments) )
                    , ( "hash", Encode.int hash )
                    ]
            in
            Encode.object
                (if detail then
                    summary
                        ++ [ ( "tree", Tree.node isValid tree )
                           , ( "commentList", Encode.list (Tree.comment config) comments )
                           ]

                 else
                    summary
                )


{-| The node counts by the names of the types that occur.
-}
types : List Int -> Value
types counts =
    List.map2 Tuple.pair (Array.toList Ast.typeNames) counts
        |> List.filter (\( _, count ) -> count > 0)
        |> List.map (Tuple.mapSecond Encode.int)
        |> Encode.object
