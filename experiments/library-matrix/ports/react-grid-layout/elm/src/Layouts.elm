module Layouts exposing (Layouts, add, disturb, empty, get, keep)

{-| The layouts that React's state, the grid's refs and Elm know by number. The original compares
layouts by identity, and shares items between them: a compaction that pushes an item of its input
also moves it in every other layout that has it.
-}

import Array
import Dict exposing (Dict)
import Model exposing (..)
import Set exposing (Set)


type alias Layouts =
    { next : Int, byNumber : Dict Int Layout }


empty : Layouts
empty =
    { next = 0, byNumber = Dict.empty }


get : Int -> Layouts -> Layout
get number { byNumber } =
    Dict.get number byNumber |> Maybe.withDefault Array.empty


{-| Stores a layout and gives its new items an identity.
-}
add : Layout -> Layouts -> ( Int, Layouts )
add layout { next, byNumber } =
    let
        identified =
            Array.indexedMap
                (\slot item ->
                    if item.origin == Nothing then
                        { item | origin = Just ( next, slot ) }

                    else
                        item
                )
                layout
    in
    ( next, { next = next + 1, byNumber = Dict.insert next identified byNumber } )


{-| Moves the given items in every layout that shares them.
-}
disturb : List Item -> Layouts -> Layouts
disturb items layouts =
    let
        note item moved =
            case item.origin of
                Just origin ->
                    Dict.insert origin item moved

                Nothing ->
                    moved

        moves =
            List.foldl note Dict.empty items

        repair item =
            case item.origin |> Maybe.andThen (\origin -> Dict.get origin moves) of
                Just moved ->
                    { item | x = moved.x, y = moved.y }

                Nothing ->
                    item
    in
    if Dict.isEmpty moves then
        layouts

    else
        { layouts | byNumber = Dict.map (\_ -> Array.map repair) layouts.byNumber }


{-| Forgets the layouts before number `since`, except for `live` ones.
-}
keep : Set Int -> Int -> Layouts -> Layouts
keep live since layouts =
    { layouts | byNumber = Dict.filter (\number _ -> number >= since || Set.member number live) layouts.byNumber }
