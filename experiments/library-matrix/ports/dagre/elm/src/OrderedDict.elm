module OrderedDict exposing (OrderedDict, empty, foldl, get, insert, keys, member, remove, singleton, values)

{-| A dictionary with string keys in insertion order, where a key that is removed and inserted again
moves to the end, as in the JS objects and `Map`s of the original. `Dict` sorts by key, so each entry
gets a sequence number: `index` finds an entry by its key, and `order` holds the same entries by
number. A lookup is one `Dict` lookup, a write changes both dictionaries, and `keys` and `values` are
one walk over `order`.
-}

import Dict exposing (Dict)


type alias Entry a =
    { seq : Int, key : String, value : a }


type alias OrderedDict a =
    { next : Int, index : Dict String (Entry a), order : Dict Int (Entry a) }


empty : OrderedDict a
empty =
    { next = 0, index = Dict.empty, order = Dict.empty }


singleton : String -> a -> OrderedDict a
singleton key value =
    insert key value empty


get : String -> OrderedDict a -> Maybe a
get key dict =
    case Dict.get key dict.index of
        Just entry ->
            Just entry.value

        Nothing ->
            Nothing


member : String -> OrderedDict a -> Bool
member key dict =
    Dict.member key dict.index


insert : String -> a -> OrderedDict a -> OrderedDict a
insert key value dict =
    case Dict.get key dict.index of
        Just { seq } ->
            let
                entry =
                    { seq = seq, key = key, value = value }
            in
            { next = dict.next, index = Dict.insert key entry dict.index, order = Dict.insert seq entry dict.order }

        Nothing ->
            let
                entry =
                    { seq = dict.next, key = key, value = value }
            in
            { next = dict.next + 1, index = Dict.insert key entry dict.index, order = Dict.insert dict.next entry dict.order }


remove : String -> OrderedDict a -> OrderedDict a
remove key dict =
    case Dict.get key dict.index of
        Just { seq } ->
            { next = dict.next, index = Dict.remove key dict.index, order = Dict.remove seq dict.order }

        Nothing ->
            dict


foldl : (String -> a -> b -> b) -> b -> OrderedDict a -> b
foldl step start dict =
    Dict.foldl (\_ entry result -> step entry.key entry.value result) start dict.order


keys : OrderedDict a -> List String
keys dict =
    Dict.foldr (\_ entry rest -> entry.key :: rest) [] dict.order


values : OrderedDict a -> List a
values dict =
    Dict.foldr (\_ entry rest -> entry.value :: rest) [] dict.order
