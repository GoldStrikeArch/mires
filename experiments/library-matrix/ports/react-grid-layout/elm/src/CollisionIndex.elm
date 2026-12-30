module CollisionIndex exposing (CollisionIndex, build, collisions, first, update)

{-| core/interaction/DragCollisionIndex: the items sorted along the compaction axis, with the largest
end up to each of them, so that a search can start behind the items that end too early. The index
knows items by their slot; the caller passes the layout they are in.
-}

import Array exposing (Array)
import Collision exposing (Axis(..), collides, compareAlong, end, pos)
import Model exposing (..)
import Numbers exposing (infinity, insertAt, isFinite, partitionPoint, removeAt)


type alias CollisionIndex =
    { axis : Axis
    , isSorted : Bool
    , isSearchable : Bool
    , sorted : Array Int
    , places : Array Place
    }


{-| Where `sorted` has an item, and the largest end up to there.
-}
type alias Place =
    { index : Int, maxEnd : Float }


build : CompactType -> Layout -> CollisionIndex
build kind slots =
    let
        axis =
            if kind == Horizontal then
                Across

            else
                Down

        isSorted =
            kind /= Free

        hasFinitePositions =
            Array.foldl (\item areFinite -> areFinite && hasFinitePosition item) True slots
    in
    refresh slots
        { start = 0, shifted = Array.length slots }
        { axis = axis
        , isSorted = isSorted
        , isSearchable = isSorted && hasFinitePositions
        , sorted =
            if isSorted then
                sortAlong axis slots (List.range 0 (Array.length slots - 1))

            else
                Array.initialize (Array.length slots) identity
        , places = Array.repeat (Array.length slots) (Place 0 0)
        }


sortAlong : Axis -> Layout -> List Int -> Array Int
sortAlong axis slots order =
    List.filterMap (\slot -> Array.get slot slots |> Maybe.map (Tuple.pair slot)) order
        |> List.sortWith (\( _, a ) ( _, b ) -> compareAlong axis a b)
        |> List.map Tuple.first
        |> Array.fromList


{-| A coordinate that is not finite breaks the order that binary search needs.
-}
hasFinitePosition : Item -> Bool
hasFinitePosition item =
    isFinite item.x && isFinite item.y


itemAt : Int -> Layout -> CollisionIndex -> Maybe ( Int, Item )
itemAt index slots { sorted } =
    case Array.get index sorted of
        Just slot ->
            Array.get slot slots |> Maybe.map (Tuple.pair slot)

        Nothing ->
            Nothing


maxEndAt : Int -> CollisionIndex -> Float
maxEndAt index { sorted, places } =
    Array.get index sorted
        |> Maybe.andThen (\slot -> Array.get slot places)
        |> Maybe.map .maxEnd
        |> Maybe.withDefault -infinity


{-| Recomputes from `start`; past `shifted`, stops once the maxima agree.
-}
refresh : Layout -> { start : Int, shifted : Int } -> CollisionIndex -> CollisionIndex
refresh slots { start, shifted } index =
    { index | places = refreshFrom start (maxEndAt (start - 1) index) shifted slots index index.places }


refreshFrom : Int -> Float -> Int -> Layout -> CollisionIndex -> Array Place -> Array Place
refreshFrom index maxEnd shifted slots collisionIndex places =
    case itemAt index slots collisionIndex of
        Just ( slot, item ) ->
            let
                itemEnd =
                    end collisionIndex.axis item

                nextMaxEnd =
                    if itemEnd <= maxEnd then
                        maxEnd

                    else if isNaN itemEnd then
                        infinity

                    else
                        itemEnd

                agrees =
                    (index > shifted) && (Array.get slot places |> Maybe.map .maxEnd) == Just nextMaxEnd
            in
            if agrees then
                places

            else
                refreshFrom (index + 1) nextMaxEnd shifted slots collisionIndex (Array.set slot (Place index nextMaxEnd) places)

        Nothing ->
            places


{-| After the item of `slot` has moved.
-}
update : Int -> Layout -> CollisionIndex -> CollisionIndex
update slot slots index =
    case ( Array.get slot slots, Array.get slot index.places ) of
        ( Just item, Just place ) ->
            let
                isSearchable =
                    index.isSearchable && hasFinitePosition item
            in
            if not index.isSorted then
                index

            else if isSearchable then
                reinsert slot item place.index slots index

            else
                refresh slots
                    { start = 0, shifted = Array.length slots }
                    { index | isSearchable = False, sorted = Array.toList index.sorted |> List.sort |> sortAlong index.axis slots }

        _ ->
            index


reinsert : Int -> Item -> Int -> Layout -> CollisionIndex -> CollisionIndex
reinsert slot item from slots index =
    let
        without =
            { index | sorted = removeAt from index.sorted }

        isBefore mid =
            case itemAt mid slots without of
                Just ( otherSlot, other ) ->
                    case compareAlong index.axis other item of
                        LT ->
                            True

                        EQ ->
                            otherSlot < slot

                        GT ->
                            False

                Nothing ->
                    False

        to =
            partitionPoint (Array.length without.sorted) isBefore
    in
    refresh slots
        { start = min from to, shifted = max from to + 1 }
        { without | sorted = insertAt to slot without.sorted }


{-| The slots of the items that `item` collides with, in sorted order.
-}
collisions : Item -> Layout -> CollisionIndex -> List Int
collisions item slots index =
    scan item slots index (::) [] |> List.reverse


{-| The first collision in the order of the layout.
-}
first : Item -> Layout -> CollisionIndex -> Maybe Item
first item slots index =
    let
        lower slot lowest =
            case lowest of
                Just other ->
                    Just (min slot other)

                Nothing ->
                    Just slot
    in
    scan item slots index lower Nothing |> Maybe.andThen (\slot -> Array.get slot slots)


scan : Item -> Layout -> CollisionIndex -> (Int -> a -> a) -> a -> a
scan item slots index visit start =
    let
        from =
            pos index.axis item

        to =
            end index.axis item

        startIndex =
            if index.isSearchable && isFinite from && not (isNaN to) then
                partitionPoint (Array.length index.sorted) (\mid -> maxEndAt mid index <= from)

            else
                0
    in
    scanFrom startIndex to item slots index visit start


scanFrom : Int -> Float -> Item -> Layout -> CollisionIndex -> (Int -> a -> a) -> a -> a
scanFrom at to item slots index visit found =
    case itemAt at slots index of
        Just ( slot, other ) ->
            if index.isSearchable && pos index.axis other >= to then
                found

            else if collides other item then
                scanFrom (at + 1) to item slots index visit (visit slot found)

            else
                scanFrom (at + 1) to item slots index visit found

        Nothing ->
            found
