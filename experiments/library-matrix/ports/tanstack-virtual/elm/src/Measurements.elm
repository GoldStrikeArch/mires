module Measurements exposing
    ( MeasurementOptions
    , Measurements
    , Range
    , VirtualItem
    , end
    , findRange
    , itemAt
    , keyAt
    , none
    , rebuild
    , rowSize
    , rowStart
    , shift
    )

import Array exposing (Array)
import Dict exposing (Dict)
import Set


type alias VirtualItem =
    { index : Int
    , key : Int
    , start : Float
    , size : Float
    , end : Float
    , lane : Int
    }


type alias Range =
    { startIndex : Int, endIndex : Int }


{-| The options a build depends on. `id` stands for the identity of the record and of the key
extractor's function: Elm has no reference equality.
-}
type alias MeasurementOptions =
    { id : Int
    , count : Int
    , paddingStart : Float
    , scrollMargin : Float
    , getItemKey : { id : Int, extract : Int -> Int }
    , enabled : Bool
    , lanes : Int
    , measuredLanes : Bool
    , gap : Float
    }


{-| The key of a row, or its item once it was read.
-}
type Slot
    = Key Int
    | Item VirtualItem


{-| `flat` holds start and size of every row, `built` the indices of the rows with an item. Every
build has its own `id`.
-}
type alias Measurements =
    { id : Int
    , count : Int
    , flat : Array Float
    , items : Array Slot
    , built : List Int
    }


none : Int -> Measurements
none id =
    Measurements id 0 Array.empty Array.empty []


number : Int -> Array Float -> Float
number index flat =
    Maybe.withDefault 0 (Array.get index flat)


rowStart : Int -> Measurements -> Float
rowStart index measurements =
    number (index * 2) measurements.flat


rowSize : Int -> Measurements -> Float
rowSize index measurements =
    number (index * 2 + 1) measurements.flat


{-| The end of the last row; nothing without rows.
-}
end : Measurements -> Maybe Float
end measurements =
    if measurements.count == 0 then
        Nothing

    else
        Just (rowStart (measurements.count - 1) measurements + rowSize (measurements.count - 1) measurements)


slotKey : Slot -> Int
slotKey slot =
    case slot of
        Key key ->
            key

        Item item ->
            item.key


keyAt : Int -> Measurements -> Int
keyAt index measurements =
    Maybe.withDefault index (Maybe.map slotKey (Array.get index measurements.items))


{-| Reads the item of a row and builds it on the first read.
-}
itemAt : Int -> Measurements -> ( VirtualItem, Measurements )
itemAt index measurements =
    case Array.get index measurements.items of
        Just (Item item) ->
            ( item, measurements )

        slot ->
            let
                start =
                    rowStart index measurements

                size =
                    rowSize index measurements

                item =
                    VirtualItem index (Maybe.withDefault index (Maybe.map slotKey slot)) start size (start + size) 0
            in
            ( item
            , { measurements
                | items = Array.set index (Item item) measurements.items
                , built = index :: measurements.built
              }
            )


sizeOf : (Int -> Float) -> Dict Int Float -> Int -> Int -> Float
sizeOf estimateSize sizes index key =
    case Dict.get key sizes of
        Just size ->
            size

        Nothing ->
            estimateSize index


{-| Only sizes changed: every later row moves by the resizes before it.
-}
shift : Int -> (Int -> Float) -> Dict Int Float -> List Int -> Measurements -> Measurements
shift id estimateSize sizes resized measurements =
    let
        indices =
            Set.toList (Set.fromList resized)

        first =
            Maybe.withDefault 0 (List.head indices)

        resize index ( deltas, flat ) =
            let
                size =
                    sizeOf estimateSize sizes index (keyAt index measurements)
            in
            ( ( index, size - number (index * 2 + 1) flat ) :: deltas, Array.set (index * 2 + 1) size flat )

        ( reversedDeltas, resizedFlat ) =
            List.foldl resize ( [], measurements.flat ) indices

        tail =
            shiftFrom first measurements.count 0 (List.reverse reversedDeltas) resizedFlat []

        ( stale, kept ) =
            List.partition (\index -> index >= first) measurements.built
    in
    { id = id
    , count = measurements.count
    , flat = Array.append (Array.slice 0 (first * 2) resizedFlat) (Array.fromList (List.reverse tail))
    , items = List.foldl (\index items -> Array.set index (Key (keyAt index measurements)) items) measurements.items stale
    , built = kept
    }


{-| The rows from `index` on, each moved by the deltas before it, last row first.
`a - b < 0` compiles to a plain comparison where `a < b` is a call.
-}
shiftFrom : Int -> Int -> Float -> List ( Int, Float ) -> Array Float -> List Float -> List Float
shiftFrom index count moved deltas flat rows =
    if index - count >= 0 then
        rows

    else
        let
            next =
                number (index * 2 + 1) flat :: (number (index * 2) flat + moved) :: rows
        in
        case deltas of
            ( resized, delta ) :: rest ->
                if resized - index == 0 then
                    shiftFrom (index + 1) count (moved + delta) rest flat next

                else
                    shiftFrom (index + 1) count moved deltas flat next

            [] ->
                shiftFrom (index + 1) count moved deltas flat next


{-| Lays out the rows from `min` on.
-}
rebuild : Int -> (Int -> Float) -> Dict Int Float -> MeasurementOptions -> Int -> Measurements -> Measurements
rebuild id estimateSize sizes options min previous =
    let
        firstStart =
            if min == 0 then
                options.paddingStart + options.scrollMargin

            else
                rowStart (min - 1) previous + rowSize (min - 1) previous + options.gap

        ( flat, items ) =
            rebuildFrom estimateSize sizes options min firstStart [] []
    in
    if min == 0 then
        { id = id
        , count = options.count
        , flat = Array.fromList (List.reverse flat)
        , items = Array.fromList (List.reverse items)
        , built = []
        }

    else
        { id = id
        , count = options.count
        , flat = Array.append (Array.slice 0 (min * 2) previous.flat) (Array.fromList (List.reverse flat))
        , items = Array.append (Array.slice 0 min previous.items) (Array.fromList (List.reverse items))
        , built = List.filter (\index -> index < min) previous.built
        }


rebuildFrom : (Int -> Float) -> Dict Int Float -> MeasurementOptions -> Int -> Float -> List Float -> List Slot -> ( List Float, List Slot )
rebuildFrom estimateSize sizes options index start flat items =
    if index - options.count >= 0 then
        ( flat, items )

    else
        let
            key =
                options.getItemKey.extract index

            size =
                sizeOf estimateSize sizes index key
        in
        rebuildFrom estimateSize sizes options (index + 1) (start + size + options.gap) (size :: start :: flat) (Key key :: items)


findRange : Measurements -> Float -> Float -> Int -> Range
findRange measurements outerSize scrollOffset lanes =
    let
        lastIndex =
            measurements.count - 1
    in
    if measurements.count <= lanes then
        Range 0 lastIndex

    else
        let
            startIndex =
                findNearestBinarySearch measurements.flat scrollOffset 0 lastIndex
        in
        Range startIndex (walk measurements.flat (scrollOffset + outerSize) lastIndex startIndex)


{-| The last row that starts at or before `value`.
-}
findNearestBinarySearch : Array Float -> Float -> Int -> Int -> Int
findNearestBinarySearch flat value low high =
    if low - high > 0 then
        if low > 0 then
            low - 1

        else
            0

    else
        let
            middle =
                (low + high) // 2

            distance =
                number (middle * 2) flat - value
        in
        if distance < 0 then
            findNearestBinarySearch flat value (middle + 1) high

        else if distance > 0 then
            findNearestBinarySearch flat value low (middle - 1)

        else
            middle


walk : Array Float -> Float -> Int -> Int -> Int
walk flat limit lastIndex endIndex =
    if endIndex - lastIndex < 0 && number (endIndex * 2) flat + number (endIndex * 2 + 1) flat - limit < 0 then
        walk flat limit lastIndex (endIndex + 1)

    else
        endIndex
