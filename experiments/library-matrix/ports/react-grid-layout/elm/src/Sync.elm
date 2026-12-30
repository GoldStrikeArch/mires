module Sync exposing (Child, DataGrid, isEqualLayout, isSameLayout, isSamePositions, rebound, synchronize)

{-| react/utils: comparing layouts and keeping one in step with the grid's children.
-}

import Array
import Collision exposing (bottom, correctBounds)
import Compaction
import Constraints exposing (boundLayout)
import Dict exposing (Dict)
import Model exposing (..)


type alias DataGrid =
    { x : Float, y : Float, w : Float, h : Float, limits : Limits }


type alias Child =
    { key : String, grid : Maybe DataGrid }


isSameNumber : Float -> Float -> Bool
isSameNumber a b =
    a == b || (isNaN a && isNaN b)


isSameItem : Item -> Item -> Bool
isSameItem a b =
    (a.i == b.i)
        && isSameNumber a.x b.x
        && isSameNumber a.y b.y
        && isSameNumber a.w b.w
        && isSameNumber a.h b.h
        && (a.limits == b.limits)
        && (a.isStatic == b.isStatic)
        && (a.isDraggable == b.isDraggable)
        && (a.isResizable == b.isResizable)
        && (a.handles == b.handles)
        && (a.constraints == b.constraints)
        && (a.isBounded == b.isBounded)


pairwise : (Item -> Item -> Bool) -> Layout -> Layout -> Bool
pairwise isSame a b =
    Array.length a == Array.length b && pairwiseFrom 0 isSame a b


pairwiseFrom : Int -> (Item -> Item -> Bool) -> Layout -> Layout -> Bool
pairwiseFrom index isSame a b =
    case ( Array.get index a, Array.get index b ) of
        ( Just first, Just second ) ->
            isSame first second && pairwiseFrom (index + 1) isSame a b

        _ ->
            True


isEqualLayout : Layout -> Layout -> Bool
isEqualLayout =
    pairwise (\a b -> a.moved == b.moved && isSameItem a b)


{-| Whether two layouts have the same items, moved or not.
-}
isSameLayout : Layout -> Layout -> Bool
isSameLayout =
    pairwise isSameItem


isSamePositions : Layout -> Layout -> Bool
isSamePositions =
    pairwise
        (\a b ->
            (a.i == b.i)
                && (a.x == b.x)
                && (a.y == b.y)
                && (a.w == b.w)
                && (a.h == b.h)
                && (a.moved == b.moved)
                && (a.isStatic == b.isStatic)
        )


indexById : Layout -> Dict String Item
indexById =
    Array.foldr (\item -> Dict.insert item.i item) Dict.empty


{-| The items of `initial` in the order of the children. A child without one is placed by its
`data-grid`, or below the others.
-}
synchronize : Compactor -> Float -> Float -> List Child -> Layout -> Layout
synchronize compactor cols maxRows children initial =
    let
        existing =
            indexById initial

        append { key, grid } layout =
            Array.push
                (case ( Dict.get key existing, grid ) of
                    ( Just item, _ ) ->
                        copy item

                    ( Nothing, Just authored ) ->
                        placeAuthored cols maxRows key authored

                    ( Nothing, Nothing ) ->
                        newItem key 0 (bottom layout) 1 1
                )
                layout
    in
    List.foldl append Array.empty children
        |> correctBounds cols
        |> Compaction.compact compactor cols
        |> .layout


placeAuthored : Float -> Float -> String -> DataGrid -> Item
placeAuthored cols maxRows key { x, y, w, h, limits } =
    let
        item =
            newItem key x y w h

        layout =
            Array.fromList [ { item | limits = limits } ]
    in
    boundLayout cols maxRows layout
        |> Maybe.withDefault layout
        |> Array.get 0
        |> Maybe.withDefault item


{-| The current layout within new bounds, with the size limits its items were authored with.
-}
rebound : Float -> Float -> List Child -> { authored : Layout, state : Layout } -> Layout
rebound cols maxRows children { authored, state } =
    let
        fromProps =
            indexById authored

        fromChildren =
            List.foldl
                (\{ key, grid } ->
                    case grid of
                        Just { limits } ->
                            Dict.insert key limits

                        Nothing ->
                            identity
                )
                Dict.empty
                children

        withLimits item =
            case ( Dict.get item.i fromProps, Dict.get item.i fromChildren ) of
                ( Just { limits }, _ ) ->
                    { item | origin = Nothing, limits = limits }

                ( Nothing, Just limits ) ->
                    { item | origin = Nothing, limits = limits }

                ( Nothing, Nothing ) ->
                    item

        merged =
            Array.map withLimits state
    in
    boundLayout cols maxRows merged |> Maybe.withDefault merged
