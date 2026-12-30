module StepMap exposing
    ( Assoc(..)
    , Changed
    , Deletion
    , MapResult
    , Range
    , Recovery
    , StepMap
    , compose
    , empty
    , foldChanged
    , fromRanges
    , invert
    , map
    , mapResult
    , numbers
    , recover
    )

{-| The ranges that a step replaced, which positions can be mapped through.
-}

import Array exposing (Array)


type alias Range =
    { start : Int, oldSize : Int, newSize : Int }


{-| An inverted map has the ranges of the original one: their sizes are to be swapped, and their starts are
positions in the document that the inverted map leads to.
-}
type alias StepMap =
    { ranges : Array Range, inverted : Bool }


empty : StepMap
empty =
    fromRanges Array.empty
fromRanges : Array Range -> StepMap
fromRanges ranges =
    { ranges = ranges, inverted = False }


invert : StepMap -> StepMap
invert stepMap =
    { stepMap | inverted = not stepMap.inverted }


{-| The ranges as start, old size and new size.
-}
numbers : StepMap -> List Int
numbers stepMap =
    Array.foldr (\range rest -> range.start :: range.oldSize :: range.newSize :: rest) [] stepMap.ranges


{-| The side of inserted content that a position stays on.
-}
type Assoc
    = Before
    | After


{-| A mapped position with what was deleted around it.
-}
type alias MapResult =
    { pos : Int, deletion : Deletion, recovery : Maybe Recovery }


{-| What was deleted: the content right before the position, right after it, on both sides at once, or on
the side that the position was associated with.
-}
type alias Deletion =
    { before : Bool, after : Bool, across : Bool, side : Bool }


{-| Where a position in a replaced range was: enough to find it again in the inverse of the map.
-}
type alias Recovery =
    { index : Int, offset : Int }


nothingDeleted : Deletion
nothingDeleted =
    { before = False, after = False, across = False, side = False }


{-| The size of a range before and after the map.
-}
sizes : StepMap -> Range -> ( Int, Int )
sizes stepMap range =
    if stepMap.inverted then
        ( range.newSize, range.oldSize )

    else
        ( range.oldSize, range.newSize )


{-| The range that a position is in or at the edge of.
-}
type Located
    = Outside Int -- The mapped position.
    | Inside { index : Int, start : Int, oldSize : Int, newSize : Int, shift : Int }


locate : Int -> StepMap -> Located
locate pos stepMap =
    locateFrom pos stepMap 0 0


locateFrom : Int -> StepMap -> Int -> Int -> Located
locateFrom pos stepMap index shift =
    case Array.get index stepMap.ranges of
        Nothing ->
            Outside (pos + shift)

        Just range ->
            let
                start =
                    if stepMap.inverted then
                        range.start - shift

                    else
                        range.start

                ( oldSize, newSize ) =
                    sizes stepMap range
            in
            if start > pos then
                Outside (pos + shift)

            else if pos <= start + oldSize then
                Inside { index = index, start = start, oldSize = oldSize, newSize = newSize, shift = shift }

            else
                locateFrom pos stepMap (index + 1) (shift + newSize - oldSize)
map : Assoc -> Int -> StepMap -> Int
map assoc pos stepMap =
    (mapResult assoc pos stepMap).pos


mapResult : Assoc -> Int -> StepMap -> MapResult
mapResult assoc pos stepMap =
    case locate pos stepMap of
        Outside mapped ->
            { pos = mapped, deletion = nothingDeleted, recovery = Nothing }

        Inside { index, start, oldSize, newSize, shift } ->
            let
                end =
                    start + oldSize

                replaced =
                    oldSize > 0

                side =
                    if replaced && pos == start then
                        Before

                    else if replaced && pos == end then
                        After

                    else
                        assoc

                isKept =
                    case assoc of
                        Before ->
                            pos == start

                        After ->
                            pos == end
            in
            { pos =
                case side of
                    Before ->
                        start + shift

                    After ->
                        start + shift + newSize
            , deletion =
                { before = replaced && pos == end
                , after = replaced && pos == start
                , across = replaced && pos /= start && pos /= end
                , side = replaced && not isKept
                }
            , recovery =
                if isKept then
                    Nothing

                else
                    Just { index = index, offset = pos - start }
            }


recover : Recovery -> StepMap -> Int
recover { index, offset } stepMap =
    let
        shift =
            if stepMap.inverted then
                0

            else
                Array.foldl (\range sum -> sum + range.newSize - range.oldSize) 0 (Array.slice 0 index stepMap.ranges)
    in
    case Array.get index stepMap.ranges of
        Just range ->
            range.start + shift + offset

        Nothing ->
            offset


{-| A replaced range with its positions before and after the map.
-}
type alias Changed =
    { oldStart : Int, oldEnd : Int, newStart : Int, newEnd : Int }


foldChanged : (Changed -> a -> a) -> a -> StepMap -> a
foldChanged add initial stepMap =
    let
        addRange range ( shift, result ) =
            let
                ( oldSize, newSize ) =
                    sizes stepMap range

                ( oldStart, newStart ) =
                    if stepMap.inverted then
                        ( range.start - shift, range.start )

                    else
                        ( range.start, range.start + shift )
            in
            ( shift + newSize - oldSize
            , add
                { oldStart = oldStart, oldEnd = oldStart + oldSize, newStart = newStart, newEnd = newStart + newSize }
                result
            )
    in
    Tuple.second (Array.foldl addRange ( 0, initial ) stepMap.ranges)


{-| One map with the effect of two, one after the other.
-}
compose : StepMap -> StepMap -> StepMap
compose first second =
    if Array.isEmpty first.ranges then
        second

    else if Array.isEmpty second.ranges then
        first

    else
        fromRanges (composeRanges (walk first) (walk second) Array.empty)


{-| Walks the ranges of a map, with their positions in the documents before (a) and after it (b). `offset` is
what the ranges before the current one have added up to.
-}
type alias Cursor =
    { map : StepMap, next : Int, fromA : Int, fromB : Int, deleted : Int, inserted : Int, offset : Int }


{-| The position of a cursor behind the last range.
-}
atEnd : Int
atEnd =
    1000000000


walk : StepMap -> Cursor
walk stepMap =
    advance { map = stepMap, next = 0, fromA = 0, fromB = 0, deleted = 0, inserted = 0, offset = 0 }


advance : Cursor -> Cursor
advance cursor =
    let
        offset =
            cursor.offset + cursor.inserted - cursor.deleted
    in
    case Array.get cursor.next cursor.map.ranges of
        Just range ->
            let
                ( deleted, inserted ) =
                    sizes cursor.map range

                ( fromA, fromB ) =
                    if cursor.map.inverted then
                        ( range.start - offset, range.start )

                    else
                        ( range.start, range.start + offset )
            in
            { map = cursor.map
            , next = cursor.next + 1
            , fromA = fromA
            , fromB = fromB
            , deleted = deleted
            , inserted = inserted
            , offset = offset
            }

        Nothing ->
            { cursor | fromA = atEnd, fromB = atEnd, deleted = 0, inserted = 0, offset = offset }


{-| A composed range that is not complete yet. It goes up to `end` in the middle document, the one between
the two maps.
-}
type alias Pending =
    { start : Int, oldSize : Int, newSize : Int, end : Int }


{-| Takes the range that comes first in the middle document. At the same place, those of the second map go
first.
-}
composeRanges : Cursor -> Cursor -> Array Range -> Array Range
composeRanges first second composed =
    let
        startWith cursor start end =
            { start = start, oldSize = cursor.deleted, newSize = cursor.inserted, end = end }
    in
    if first.fromA == atEnd && second.fromA == atEnd then
        composed

    else if first.fromB < second.fromA then
        absorb composed (startWith first first.fromA (first.fromB + first.inserted)) (advance first) second

    else
        absorb composed
            (startWith second (second.fromA - first.offset) (second.fromA + second.deleted))
            first
            (advance second)


{-| Takes in the ranges of both maps that touch the pending one.
-}
absorb : Array Range -> Pending -> Cursor -> Cursor -> Array Range
absorb composed pending first second =
    let
        extend cursor start end =
            let
                overlap =
                    min end pending.end - start
            in
            { pending
                | oldSize = pending.oldSize + cursor.deleted - overlap
                , newSize = pending.newSize + cursor.inserted - overlap
                , end = max pending.end end
            }
    in
    if first.fromB < pending.end && first.fromB < second.fromA then
        absorb composed (extend first first.fromB (first.fromB + first.inserted)) (advance first) second

    else if second.fromA < pending.end then
        absorb composed (extend second second.fromA (second.fromA + second.deleted)) first (advance second)

    else
        composeRanges first
            second
            (Array.push { start = pending.start, oldSize = pending.oldSize, newSize = pending.newSize } composed)
