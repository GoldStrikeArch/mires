module Tree exposing (comment, node)

{-| The ESTree JSON of the detail cases.
-}

import Array
import Ast exposing (Field(..), Literal(..), Location, Node, Position, RegExp)
import Json.Encode as Encode exposing (Value)
import State exposing (Comment, Config)


node : (RegExp -> Bool) -> Node -> Value
node isValid tree =
    let
        type_ =
            Array.get (Ast.ordinal tree.data) Ast.typeNames |> Maybe.withDefault ""
    in
    Encode.object
        (( "type", Encode.string type_ )
            :: span tree
            ++ List.concatMap (field isValid) (Ast.fields tree.data)
        )


comment : Config -> Comment -> Value
comment config value =
    let
        type_ =
            if value.block then
                "Block"

            else
                "Line"
    in
    Encode.object
        (( "type", Encode.string type_ )
            :: span (State.commentSpan config value)
            ++ [ ( "value", Encode.string value.text ) ]
        )


span : { a | start : Int, end : Int, loc : Maybe Location, range : Maybe ( Int, Int ) } -> List ( String, Value )
span { start, end, loc, range } =
    List.filterMap identity
        [ Just ( "start", Encode.int start )
        , Just ( "end", Encode.int end )
        , Maybe.map (Tuple.pair "loc" << location) loc
        , Maybe.map (\( first, last ) -> ( "range", Encode.list Encode.int [ first, last ] )) range
        ]


location : Location -> Value
location { start, end } =
    Encode.object [ ( "start", position start ), ( "end", position end ) ]


position : Position -> Value
position { line, column } =
    Encode.object [ ( "line", Encode.int line ), ( "column", Encode.int column ) ]


field : (RegExp -> Bool) -> ( String, Field ) -> List ( String, Value )
field isValid ( name, content ) =
    case content of
        Value value ->
            literal isValid value

        Text text ->
            [ ( name, Encode.string text ) ]

        OptionalText text ->
            [ ( name, optional Encode.string text ) ]

        Flag value ->
            [ ( name, Encode.bool value ) ]

        Child child ->
            [ ( name, node isValid child ) ]

        OptionalChild child ->
            [ ( name, optional (node isValid) child ) ]

        Children children ->
            [ ( name, Encode.list (node isValid) children ) ]

        OptionalChildren children ->
            [ ( name, Encode.list (optional (node isValid)) children ) ]


literal : (RegExp -> Bool) -> Literal -> List ( String, Value )
literal isValid value =
    case value of
        NullLiteral ->
            [ ( "value", Encode.null ) ]

        BooleanLiteral bool ->
            [ ( "value", Encode.bool bool ) ]

        NumberLiteral number ->
            [ ( "value", Encode.float number ) ]

        StringLiteral text ->
            [ ( "value", Encode.string text ) ]

        BigIntLiteral digits ->
            [ ( "value", Encode.null ), ( "bigint", Encode.string digits ) ]

        RegExpLiteral regExp ->
            [ ( "value"
              , if isValid regExp then
                    Encode.object []

                else
                    Encode.null
              )
            , ( "regex"
              , Encode.object [ ( "pattern", Encode.string regExp.pattern ), ( "flags", Encode.string regExp.flags ) ]
              )
            ]


optional : (a -> Value) -> Maybe a -> Value
optional encode =
    Maybe.map encode >> Maybe.withDefault Encode.null
