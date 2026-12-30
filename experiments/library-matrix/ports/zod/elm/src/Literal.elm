module Literal exposing (Key, Literal(..), LiteralSet, encode, fromList, key, member, read, remove, toText, union)

{-| The primitives that enums, literals and discriminators hold, and sets of them.
-}

import Json.Encode as Encode
import Set exposing (Set)
import Value exposing (Value)


type Literal
    = UndefinedLiteral
    | NullLiteral
    | BooleanLiteral Bool
    | NumberLiteral Float
    | TextLiteral String


{-| Elm's sets and dictionaries take comparable keys only: the number tells the type.
-}
type alias Key =
    ( Int, String )


{-| A JavaScript `Set`: `members` in the order they were added, and their keys.
-}
type alias LiteralSet =
    { members : List Literal, keys : Set Key }


{-| `Nothing` for an object, which no set here contains.
-}
read : Value -> Value -> Maybe Literal
read undefined value =
    case Value.view undefined value of
        Value.Undefined ->
            Just UndefinedLiteral

        Value.Null ->
            Just NullLiteral

        Value.Boolean bool ->
            Just (BooleanLiteral bool)

        Value.Number float ->
            Just (NumberLiteral float)

        Value.Text string ->
            Just (TextLiteral string)

        _ ->
            Nothing


key : Literal -> Key
key literal =
    case literal of
        TextLiteral string ->
            ( 4, string )

        NumberLiteral _ ->
            ( 3, toText literal )

        BooleanLiteral _ ->
            ( 2, toText literal )

        NullLiteral ->
            ( 1, "" )

        UndefinedLiteral ->
            ( 0, "" )


{-| `String(literal)`.
-}
toText : Literal -> String
toText literal =
    case literal of
        UndefinedLiteral ->
            "undefined"

        NullLiteral ->
            "null"

        BooleanLiteral True ->
            "true"

        BooleanLiteral False ->
            "false"

        NumberLiteral float ->
            String.fromFloat float

        TextLiteral string ->
            string


encode : Value -> Literal -> Value
encode undefined literal =
    case literal of
        UndefinedLiteral ->
            undefined

        NullLiteral ->
            Encode.null

        BooleanLiteral bool ->
            Encode.bool bool

        NumberLiteral float ->
            Encode.float float

        TextLiteral string ->
            Encode.string string


fromList : List Literal -> LiteralSet
fromList literals =
    let
        add literal set =
            if member literal set then
                set

            else
                { members = literal :: set.members, keys = Set.insert (key literal) set.keys }

        reversed =
            List.foldl add { members = [], keys = Set.empty } literals
    in
    { reversed | members = List.reverse reversed.members }


member : Literal -> LiteralSet -> Bool
member literal set =
    Set.member (key literal) set.keys


union : LiteralSet -> LiteralSet -> LiteralSet
union first second =
    fromList (first.members ++ second.members)


remove : Literal -> LiteralSet -> LiteralSet
remove literal set =
    { members = List.filter (\other -> key other /= key literal) set.members, keys = Set.remove (key literal) set.keys }
