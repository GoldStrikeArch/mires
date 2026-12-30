module Arena exposing (Arena, add, empty, get, remove, set, update)

{-| Values that refer to one another by number, where Preact has mutable objects.
-}

import Array exposing (Array)


type Arena a
    = Arena (Array (Maybe a))


empty : Arena a
empty =
    Arena Array.empty


{-| Adds a value and returns its number.
-}
add : a -> Arena a -> ( Int, Arena a )
add value (Arena items) =
    ( Array.length items, Arena (Array.push (Just value) items) )


get : Int -> Arena a -> Maybe a
get id (Arena items) =
    Array.get id items |> Maybe.withDefault Nothing


set : Int -> a -> Arena a -> Arena a
set id value (Arena items) =
    Arena (Array.set id (Just value) items)


update : Int -> (a -> a) -> Arena a -> Arena a
update id change arena =
    case get id arena of
        Just value ->
            set id (change value) arena

        Nothing ->
            arena


remove : Int -> Arena a -> Arena a
remove id (Arena items) =
    Arena (Array.set id Nothing items)
