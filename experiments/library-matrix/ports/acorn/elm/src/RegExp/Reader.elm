module RegExp.Reader exposing
    ( Eaten(..)
    , Mode
    , Reader
    , andThen
    , at
    , char
    , current
    , isOneOf
    , lookahead
    , many
    , oneOf
    , optionally
    , pair
    , require
    , start
    , value
    )

{-| The state of the regular expression validator, and how it eats a pattern.

A construct that is not there gives the reader back as it was, so nothing has to be restored.

-}

import Dict exposing (Dict)
import Text


{-| `unicode` is set if the pattern is a sequence of code points and not of UTF-16 units, `sets` with the
`v` flag, and `named` if `\k` is always a reference to a named group.
-}
type alias Mode =
    { source : String
    , ecmaVersion : Int
    , unicode : Bool
    , sets : Bool
    , named : Bool
    }


{-| `value` is the character or number read last, and `strings` tells whether the class construct read
last can match strings of other lengths than one.

A branch is an alternative of a disjunction, as its number and those of the branches around it. Groups of
the same name must be in alternatives that exclude each other.

-}
type alias Reader =
    { mode : Mode
    , pos : Int
    , value : Int
    , name : String
    , strings : Bool
    , quantifiable : Bool
    , groups : Int
    , maxBackReference : Int
    , groupNames : Dict String (List (List Int))
    , backReferences : List String
    , branch : List Int
    , branches : Int
    }


type Eaten
    = Ate Reader
    | NotThere
    | Invalid String


start : Mode -> Reader
start mode =
    { mode = mode
    , pos = 0
    , value = 0
    , name = ""
    , strings = False
    , quantifiable = False
    , groups = 0
    , maxBackReference = 0
    , groupNames = Dict.empty
    , backReferences = []
    , branch = []
    , branches = 0
    }



-- CHARACTERS


{-| The character at the index, as a code point if `unicode` is set.
-}
at : Bool -> Int -> Reader -> Int
at unicode index { mode } =
    if unicode then
        Text.charAt index mode.source

    else
        Text.unitAt index mode.source


current : Reader -> Int
current reader =
    at reader.mode.unicode reader.pos reader


lookahead : Reader -> Int
lookahead reader =
    at reader.mode.unicode (reader.pos + Text.width (current reader)) reader


char : Char -> Reader -> Eaten
char expected reader =
    if current reader == Char.toCode expected then
        Ate { reader | pos = reader.pos + 1 }

    else
        NotThere


{-| Two characters or none.
-}
pair : Char -> Char -> Reader -> Eaten
pair first second reader =
    char first reader |> andThen (char second)


{-| Eats the current character, which stands for the value.
-}
value : Int -> Reader -> Eaten
value code reader =
    Ate { reader | pos = reader.pos + Text.width (current reader), value = code }


isOneOf : String -> Int -> Bool
isOneOf chars code =
    String.any (\expected -> Char.toCode expected == code) chars



-- COMBINATIONS


andThen : (Reader -> Eaten) -> Eaten -> Eaten
andThen continue eaten =
    case eaten of
        Ate reader ->
            continue reader

        _ ->
            eaten


oneOf : List (Reader -> Eaten) -> Reader -> Eaten
oneOf eaters reader =
    case eaters of
        [] ->
            NotThere

        eater :: others ->
            case eater reader of
                NotThere ->
                    oneOf others reader

                eaten ->
                    eaten


optionally : (Reader -> Eaten) -> Reader -> Eaten
optionally eater reader =
    case eater reader of
        NotThere ->
            Ate reader

        eaten ->
            eaten


many : (Reader -> Eaten) -> Reader -> Eaten
many eater reader =
    case eater reader of
        Ate after ->
            many eater after

        NotThere ->
            Ate reader

        Invalid message ->
            Invalid message


require : String -> Eaten -> Eaten
require message eaten =
    if eaten == NotThere then
        Invalid message

    else
        eaten
