module Report exposing (failure, success)

{-| The full results for `detail`.
-}

import Digest
import Dict
import Issue exposing (Bound, Details(..), Format(..), PathKey(..), ZodIssue(..))
import Json.Encode as Encode
import Literal
import Value exposing (Value)


success : Value -> Value
success value =
    Encode.object [ ( "success", Encode.bool True ), ( "data", value ) ]


failure : Value -> List ZodIssue -> Value
failure undefined issues =
    Encode.object
        [ ( "success", Encode.bool False )
        , ( "issues", Encode.list (issue undefined) issues )
        , ( "flat", flatten issues )
        ]


{-| An issue with its fields in the order of libraries/zod/program.mjs.
-}
issue : Value -> ZodIssue -> Value
issue undefined (ZodIssue { details, path, message }) =
    Encode.object
        (( "code", Encode.string (Digest.code details) )
            :: fields undefined details
            ++ [ ( "path", Encode.list pathKey path ), ( "message", Encode.string message ) ]
        )


pathKey : PathKey -> Value
pathKey key =
    case key of
        Index index ->
            Encode.int index

        Name name ->
            Encode.string name


fields : Value -> Details -> List ( String, Value )
fields undefined details =
    let
        given key =
            Maybe.map (\text -> [ ( key, Encode.string text ) ]) >> Maybe.withDefault []
    in
    case details of
        InvalidType { expected, received, format } ->
            ( "expected", Encode.string expected ) :: given "received" received ++ given "format" format

        InvalidValue values ->
            [ ( "values", Encode.list (Literal.encode undefined) values ) ]

        TooBig limits ->
            bound "maximum" limits ++ given "note" limits.note

        TooSmall limits ->
            bound "minimum" limits ++ given "note" limits.note

        InvalidFormat format ->
            formatFields format

        NotMultipleOf divisor ->
            [ ( "origin", Encode.string "number" ), ( "divisor", Encode.float divisor ) ]

        UnrecognizedKeys keys ->
            [ ( "keys", Encode.list Encode.string keys ) ]

        InvalidKey issues ->
            [ ( "origin", Encode.string "record" ), ( "issues", Encode.list (issue undefined) issues ) ]

        InvalidUnion errors ->
            [ ( "errors", Encode.list (Encode.list (issue undefined)) errors ) ]

        NoMatchingDiscriminator discriminator options ->
            [ ( "discriminator", Encode.string discriminator )
            , ( "options", Encode.list (Literal.encode undefined) options )
            , ( "note", Encode.string "No matching discriminator" )
            , ( "errors", Encode.list identity [] )
            ]

        Custom ->
            []


bound : String -> Bound -> List ( String, Value )
bound limitKey { origin, limit, inclusive, exact } =
    [ ( "origin", Encode.string origin ), ( limitKey, Encode.float limit ), ( "inclusive", Encode.bool inclusive ) ]
        ++ (if exact then
                [ ( "exact", Encode.bool True ) ]

            else
                []
           )


formatFields : Format -> List ( String, Value )
formatFields format =
    let
        show name key detail =
            [ ( "format", Encode.string name ), ( "origin", Encode.string "string" ), ( key, Encode.string detail ) ]
    in
    case format of
        Named named ->
            case named.pattern of
                Just pattern ->
                    show named.format "pattern" pattern

                Nothing ->
                    [ ( "format", Encode.string named.format ) ]

        Regex pattern ->
            show "regex" "pattern" pattern

        Includes part ->
            show "includes" "includes" part

        StartsWith start ->
            show "starts_with" "prefix" start

        EndsWith end ->
            show "ends_with" "suffix" end


{-| Zod's `flattenError`.
-}
flatten : List ZodIssue -> Value
flatten issues =
    let
        add (ZodIssue { path, message }) state =
            case path of
                [] ->
                    { state | form = message :: state.form }

                key :: _ ->
                    let
                        name =
                            case key of
                                Index index ->
                                    String.fromInt index

                                Name text ->
                                    text
                    in
                    case Dict.get name state.fields of
                        Just messages ->
                            { state | fields = Dict.insert name (message :: messages) state.fields }

                        Nothing ->
                            { state | order = name :: state.order, fields = Dict.insert name [ message ] state.fields }

        flat =
            List.foldl add { form = [], order = [], fields = Dict.empty } issues

        messageList =
            List.reverse >> Encode.list Encode.string

        fieldErrors name =
            ( name, Dict.get name flat.fields |> Maybe.withDefault [] |> messageList )
    in
    Encode.object
        [ ( "formErrors", messageList flat.form )
        , ( "fieldErrors", Encode.object (List.reverse flat.order |> List.map fieldErrors) )
        ]
