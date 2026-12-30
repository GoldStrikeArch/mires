module Named exposing (Named, empty, foldl, fromList, get, isEmpty, map, member, set, toList)

{-| Values by name, in the order they were added. A `Dict` is sorted, so the names are kept beside one.
-}

import Array exposing (Array)
import Dict exposing (Dict)


type alias Named a =
    { names : Array String, values : Dict String a }


empty : Named a
empty =
    { names = Array.empty, values = Dict.empty }


fromList : List ( String, a ) -> Named a
fromList fields =
    List.foldl (\( name, value ) -> set name value) empty fields


isEmpty : Named a -> Bool
isEmpty named =
    Array.isEmpty named.names


member : String -> Named a -> Bool
member name named =
    Dict.member name named.values


get : String -> Named a -> Maybe a
get name named =
    Dict.get name named.values


{-| Replaces a value in its place, or adds it at the end.
-}
set : String -> a -> Named a -> Named a
set name value named =
    { names =
        if member name named then
            named.names

        else
            Array.push name named.names
    , values = Dict.insert name value named.values
    }


foldl : (String -> a -> b -> b) -> b -> Named a -> b
foldl add initial named =
    let
        addName name result =
            case get name named of
                Just value ->
                    add name value result

                Nothing ->
                    result
    in
    Array.foldl addName initial named.names


map : (String -> a -> b) -> Named a -> Named b
map change named =
    { names = named.names, values = Dict.map change named.values }


toList : Named a -> List ( String, a )
toList named =
    List.reverse (foldl (\name value fields -> ( name, value ) :: fields) [] named)
