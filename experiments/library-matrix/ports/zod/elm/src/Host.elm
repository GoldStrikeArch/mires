module Host exposing (Answers, Query(..), answer, empty, lookup, request)

{-| Results of the host operations that Elm cannot perform. The parser may reach new
checks after a negative answer, so keep the answers for the rest of this batch.
-}

import Dict exposing (Dict)


type Query
    = Url String
    | Matches String String String


type alias Answers =
    { urls : Dict String Bool
    , matches : Dict ( String, String, String ) ( Bool, String )
    }


empty : Answers
empty =
    { urls = Dict.empty, matches = Dict.empty }


request : Query -> ( Maybe ( String, String ), String )
request query =
    case query of
        Url text ->
            ( Nothing, text )

        Matches source flags text ->
            ( Just ( source, flags ), text )


answer : ( Query, ( Bool, String ) ) -> Answers -> Answers
answer ( query, ( passed, shown ) ) answers =
    case query of
        Url text ->
            { answers | urls = Dict.insert text passed answers.urls }

        Matches source flags text ->
            { answers | matches = Dict.insert ( source, flags, text ) ( passed, shown ) answers.matches }


lookup : Query -> Answers -> Maybe ( Bool, String )
lookup query answers =
    case query of
        Url text ->
            Dict.get text answers.urls |> Maybe.map (\passed -> ( passed, "" ))

        Matches source flags text ->
            Dict.get ( source, flags, text ) answers.matches
