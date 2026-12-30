module Keyed exposing (Keyed, empty, fromArray, fromList, get, insert, isEmpty, map, member, toList)

{-| Records by id, in the order of insertion, like the maps of JavaScript. A Dict is in the order of its keys.
-}

import Array exposing (Array)
import Dict exposing (Dict)


type alias Keyed record =
    { positions : Dict String Int, records : Array record }


empty : Keyed record
empty =
    { positions = Dict.empty, records = Array.empty }


fromArray : Array { record | id : String } -> Keyed { record | id : String }
fromArray records =
    Array.foldl insert empty records


fromList : List { record | id : String } -> Keyed { record | id : String }
fromList records =
    List.foldl insert empty records


toList : Keyed record -> List record
toList { records } =
    Array.toList records


isEmpty : Keyed record -> Bool
isEmpty { records } =
    Array.isEmpty records


member : String -> Keyed record -> Bool
member id { positions } =
    Dict.member id positions


get : String -> Keyed record -> Maybe record
get id { positions, records } =
    Dict.get id positions |> Maybe.andThen (\position -> Array.get position records)


{-| Adds a record, or replaces the one with its id.
-}
insert : { record | id : String } -> Keyed { record | id : String } -> Keyed { record | id : String }
insert record { positions, records } =
    case Dict.get record.id positions of
        Just position ->
            { positions = positions, records = Array.set position record records }

        Nothing ->
            { positions = Dict.insert record.id (Array.length records) positions, records = Array.push record records }


{-| The change must keep the ids.
-}
map : (record -> record) -> Keyed record -> Keyed record
map change { positions, records } =
    { positions = positions, records = Array.map change records }
