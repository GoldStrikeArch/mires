module LaneIndex exposing (LaneIndex, add, collisionsAfter, covers, empty, firstCollision, isWorthwhile, remove, stopPosition)

{-| core/compaction/cellIndex: the items of each column (or row), sorted by position. The index knows
items by their place in the array that the caller passes.
-}

import Array exposing (Array)
import Collision exposing (Axis, cross, crossSize, end, pos, size)
import Dict exposing (Dict)
import Model exposing (..)
import Numbers exposing (insertAt, isInteger, partitionPoint, removeAt)
import Set exposing (Set)


{-| `longest` is the longest item added: how far before a query an overlap can start. An item that
the query of number `stamp` has found has that number in `stamps`.
-}
type alias LaneIndex =
    { axis : Axis, lanes : Dict Int (Array Int), longest : Float, stamp : Int, stamps : Array Int }


empty : Axis -> Int -> LaneIndex
empty axis capacity =
    { axis = axis, lanes = Dict.empty, longest = 0, stamp = 0, stamps = Array.repeat capacity 0 }


{-| The lanes that an item crosses.
-}
lanesOf : Axis -> Item -> List Int
lanesOf axis item =
    let
        lane =
            truncate (cross axis item)
    in
    List.range lane (lane + truncate (crossSize axis item) - 1)


posAt : Axis -> Int -> Array Int -> Array Item -> Maybe Float
posAt axis k lane items =
    Array.get k lane
        |> Maybe.andThen (\index -> Array.get index items)
        |> Maybe.map (pos axis)


{-| The first place in the lane whose item starts at or after `from`.
-}
lowerBound : Axis -> Array Int -> Float -> Array Item -> Int
lowerBound axis lane from items =
    partitionPoint (Array.length lane)
        (\mid ->
            case posAt axis mid lane items of
                Just start ->
                    start < from

                Nothing ->
                    False
        )


add : Array Item -> Int -> LaneIndex -> LaneIndex
add items index laneIndex =
    case Array.get index items of
        Just item ->
            let
                axis =
                    laneIndex.axis

                insert unit =
                    Dict.update unit
                        (\existing ->
                            let
                                lane =
                                    Maybe.withDefault Array.empty existing
                            in
                            Just (insertAt (lowerBound axis lane (pos axis item + 1) items) index lane)
                        )
            in
            { laneIndex
                | longest = max laneIndex.longest (size axis item)
                , lanes = List.foldl insert laneIndex.lanes (lanesOf axis item)
            }

        Nothing ->
            laneIndex


remove : Array Item -> Int -> LaneIndex -> LaneIndex
remove items index laneIndex =
    case Array.get index items of
        Just item ->
            let
                axis =
                    laneIndex.axis

                without lane =
                    case placeFrom (lowerBound axis lane (pos axis item) items) index lane of
                        Just k ->
                            removeAt k lane

                        Nothing ->
                            lane
            in
            { laneIndex
                | lanes = List.foldl (\unit -> Dict.update unit (Maybe.map without)) laneIndex.lanes (lanesOf axis item)
            }

        Nothing ->
            laneIndex


placeFrom : Int -> Int -> Array Int -> Maybe Int
placeFrom k index lane =
    case Array.get k lane of
        Just other ->
            if other == index then
                Just k

            else
                placeFrom (k + 1) index lane

        Nothing ->
            Nothing


foldLanes : (Array Int -> a -> a) -> a -> Item -> LaneIndex -> a
foldLanes visit start item { axis, lanes } =
    List.foldl
        (\unit result ->
            case Dict.get unit lanes of
                Just lane ->
                    visit lane result

                Nothing ->
                    result
        )
        start
        (lanesOf axis item)


foldOverlaps : (Int -> a -> a) -> a -> Item -> Array Item -> LaneIndex -> a
foldOverlaps visit start query items laneIndex =
    let
        axis =
            laneIndex.axis

        from =
            pos axis query

        to =
            end axis query

        visitFrom k lane result =
            case Array.get k lane of
                Just index ->
                    case Array.get index items of
                        Just item ->
                            if pos axis item >= to then
                                result

                            else if end axis item > from then
                                visitFrom (k + 1) lane (visit index result)

                            else
                                visitFrom (k + 1) lane result

                        Nothing ->
                            result

                Nothing ->
                    result
    in
    foldLanes (\lane -> visitFrom (lowerBound axis lane (from - laneIndex.longest + 1) items) lane) start query laneIndex


{-| The colliding item with the lowest index.
-}
firstCollision : Item -> Array Item -> LaneIndex -> Maybe Item
firstCollision query items laneIndex =
    let
        lowest =
            foldOverlaps
                (\index first ->
                    if first < 0 || index < first then
                        index

                    else
                        first
                )
                -1
                query
                items
                laneIndex
    in
    Array.get lowest items


{-| The indices after `after` of the items that collide with `query`, in order.
-}
collisionsAfter : Int -> Item -> Array Item -> LaneIndex -> ( List Int, LaneIndex )
collisionsAfter after query items laneIndex =
    let
        stamp =
            laneIndex.stamp + 1

        visit index ( found, stamps ) =
            if index <= after || Array.get index stamps == Just stamp then
                ( found, stamps )

            else
                ( index :: found, Array.set index stamp stamps )

        ( hits, stamped ) =
            foldOverlaps visit ( [], laneIndex.stamps ) query items laneIndex
    in
    ( List.sort hits, { laneIndex | stamp = stamp, stamps = stamped } )


{-| Where `query`, which collides with nothing, stops on its way to 0: the first position that
collides, so that the caller resolves it and pushes later items.
-}
stopPosition : Item -> Array Item -> LaneIndex -> Float
stopPosition query items laneIndex =
    let
        axis =
            laneIndex.axis

        searchFrom k lane best =
            case Array.get k lane |> Maybe.andThen (\index -> Array.get index items) of
                Just item ->
                    if pos axis item + laneIndex.longest > best then
                        searchFrom (k - 1) lane (max best (end axis item))

                    else
                        best

                Nothing ->
                    best

        stop =
            foldLanes (\lane -> searchFrom (lowerBound axis lane (pos axis query) items - 1) lane) 0 query laneIndex
    in
    if stop > 0 then
        stop - 1

    else
        0


maxColumns : Float
maxColumns =
    48


minIndexedItems : Int
minIndexedItems =
    32


maxLanesPerItem : Float
maxLanesPerItem =
    32


isSafeInteger : Float -> Bool
isSafeInteger value =
    isInteger value && abs value <= 9007199254740991


{-| Whether an index covers this layout: whole, unique and not too wide.
-}
covers : Float -> Layout -> Bool
covers cols layout =
    (Array.length layout >= minIndexedItems)
        && isInteger cols
        && (cols >= 1)
        && (cols <= maxColumns)
        && coversItems cols { ids = Set.empty, maxBottom = 0, totalH = 0 } (Array.toList layout)


coversItems : Float -> { ids : Set String, maxBottom : Float, totalH : Float } -> List Item -> Bool
coversItems cols { ids, maxBottom, totalH } items =
    case items of
        [] ->
            True

        item :: rest ->
            let
                isWhole =
                    isInteger item.x && isInteger item.y && isInteger item.w && isInteger item.h

                fits =
                    (item.x >= 0) && (item.y >= 0) && (item.w >= 1) && (item.h >= 1) && (item.w <= cols) && (item.x + item.w <= maxColumns)

                next =
                    { ids = Set.insert item.i ids, maxBottom = max maxBottom (item.y + item.h), totalH = totalH + item.h }
            in
            not (Set.member item.i ids)
                && isWhole
                && fits
                && isSafeInteger (item.y + item.h)
                && isSafeInteger (next.maxBottom + 2 * next.totalH)
                && coversItems cols next rest


isWorthwhile : Axis -> Layout -> Bool
isWorthwhile axis layout =
    let
        count item ( lanes, movable ) =
            ( lanes + crossSize axis item
            , if item.isStatic then
                movable

              else
                movable + 1
            )

        ( allLanes, allMovable ) =
            Array.foldl count ( 0, 0 ) layout
    in
    allLanes <= maxLanesPerItem * allMovable
