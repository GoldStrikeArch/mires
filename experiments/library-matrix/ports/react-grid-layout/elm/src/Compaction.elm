module Compaction exposing (Compacted, compact, defaultCompactor)

{-| core/compaction/classic and core/compactors.
-}

import Array exposing (Array)
import Collision exposing (Axis(..), bottom, collides, compareAlong, cross, crossSize, end, normalize, pos, rowsLater, setPos, size)
import Dict exposing (Dict)
import LaneIndex exposing (LaneIndex)
import Model exposing (..)
import Numbers exposing (infinity)


{-| Compaction pushes later items of its input out of the way before it copies them. `input` is the
input afterwards, and `pushed` has the slots that differ.
-}
type alias Compacted =
    { layout : Layout, input : Layout, pushed : List Int }


defaultCompactor : Compactor
defaultCompactor =
    { kind = Vertical, allowOverlap = False, preventCollision = False }


compact : Compactor -> Float -> Layout -> Compacted
compact { kind, allowOverlap } cols input =
    case ( kind, allowOverlap ) of
        ( Vertical, False ) ->
            compactAlong Down cols input

        ( Horizontal, False ) ->
            compactAlong Across cols input

        _ ->
            { layout = Array.map copy (normalize input), input = input, pushed = [] }


{-| One pass over a layout, sorted along the axis; the items are placed one after another. `placed`
starts with the static items. The lanes index `placed`, and the items of `sorted` still to come.
-}
type alias Pass =
    { axis : Axis
    , cols : Float
    , sorted : Array Item
    , firstIndices : Dict String Int
    , hasStatics : Bool
    , placed : Array Item
    , placedLanes : Maybe LaneIndex
    , pendingLanes : Maybe LaneIndex
    , pushed : List Int
    }


startPass : Axis -> Float -> Array Item -> Array Item -> Pass
startPass axis cols statics sorted =
    let
        hasStatics =
            not (Array.isEmpty statics)

        isIndexed =
            LaneIndex.covers cols sorted && LaneIndex.isWorthwhile axis sorted

        addMovable ( index, item ) lanes =
            if item.isStatic then
                lanes

            else
                LaneIndex.add sorted index lanes
    in
    { axis = axis
    , cols = cols
    , sorted = sorted
    , firstIndices =
        Array.toIndexedList sorted
            |> List.foldr (\( index, item ) -> Dict.insert item.i index) Dict.empty
    , hasStatics = hasStatics
    , placed = statics
    , placedLanes =
        if isIndexed then
            Just (List.foldl (LaneIndex.add statics) (LaneIndex.empty axis (Array.length sorted)) (List.range 0 (Array.length statics - 1)))

        else
            Nothing
    , pendingLanes =
        if isIndexed && hasStatics then
            Just (List.foldl addMovable (LaneIndex.empty axis (Array.length sorted)) (Array.toIndexedList sorted))

        else
            Nothing
    , pushed = []
    }


compactAlong : Axis -> Float -> Layout -> Compacted
compactAlong axis cols input =
    let
        layout =
            normalize input

        order =
            Array.toIndexedList layout |> List.sortWith (\( _, a ) ( _, b ) -> compareAlong axis a b)

        sorted =
            Array.fromList (List.map Tuple.second order)

        slots =
            Array.fromList (List.map Tuple.first order)

        statics =
            Array.filter .isStatic layout

        maxY =
            if axis == Down then
                bottom statics

            else
                0

        ( output, pass ) =
            compactFrom 0 slots maxY layout (startPass axis cols statics sorted)

        restore index ( current, changed ) =
            case ( Array.get index slots, Array.get index pass.sorted ) of
                ( Just slot, Just item ) ->
                    case Array.get slot input of
                        Just original ->
                            -- Normalization replaced the items that it changed, so that they are not the input's.
                            if original.origin == item.origin then
                                ( Array.set slot item current, slot :: changed )

                            else
                                ( current, changed )

                        Nothing ->
                            ( current, changed )

                _ ->
                    ( current, changed )

        ( after, pushed ) =
            List.foldl restore ( input, [] ) pass.pushed
    in
    { layout = output, input = after, pushed = pushed }


compactFrom : Int -> Array Int -> Float -> Layout -> Pass -> ( Layout, Pass )
compactFrom index slots maxY output pass =
    case ( Array.get index slots, Array.get index pass.sorted ) of
        ( Just slot, Just item ) ->
            if item.isStatic then
                compactFrom (index + 1) slots maxY (Array.set slot (settled item) output) pass

            else
                let
                    ( compacted, next ) =
                        place maxY (copy item) pass
                in
                compactFrom (index + 1)
                    slots
                    (max maxY (compacted.y + compacted.h))
                    (Array.set slot (settled compacted) output)
                    next

        _ ->
            ( output, pass )


settled : Item -> Item
settled item =
    { item | origin = Nothing, moved = False }


place : Float -> Item -> Pass -> ( Item, Pass )
place maxY item pass =
    let
        inside =
            { item
                | x = max item.x 0
                , y =
                    if pass.axis == Down then
                        min maxY (max item.y 0)

                    else
                        max item.y 0
            }

        ( free, next ) =
            resolve (moveTowardOrigin pass.axis pass inside) pass

        placed =
            Array.push free next.placed
    in
    ( free
    , { next
        | placed = placed
        , placedLanes = Maybe.map (LaneIndex.add placed (Array.length placed - 1)) next.placedLanes
      }
    )


{-| Moves the item behind the ones it collides with.
-}
resolve : Item -> Pass -> ( Item, Pass )
resolve item pass =
    case blockerOf item pass of
        Just blocker ->
            let
                moveTo =
                    end pass.axis blocker

                next =
                    pushLater (setPos pass.axis (pos pass.axis item + 1) item) (indexOf item pass) moveTo pass

                moved =
                    setPos pass.axis moveTo item
            in
            if pass.axis == Across then
                resolve (wrapOverflow next moved) next

            else
                resolve moved next

        Nothing ->
            ( setPos pass.axis (max (pos pass.axis item) 0) item, pass )


indexOf : Item -> Pass -> Int
indexOf item pass =
    Dict.get item.i pass.firstIndices |> Maybe.withDefault -1


blockerOf : Item -> Pass -> Maybe Item
blockerOf item pass =
    case pass.placedLanes of
        Just lanes ->
            LaneIndex.firstCollision item pass.placed lanes

        Nothing ->
            firstBlocker 0 item pass.placed


firstBlocker : Int -> Item -> Array Item -> Maybe Item
firstBlocker index item placed =
    case Array.get index placed of
        Just other ->
            if collides other item then
                Just other

            else
                firstBlocker (index + 1) item placed

        Nothing ->
            Nothing


{-| Pushes the items after `index` that `item` hits, one unit into the way that it will go. Those are
items of the input layout, which are compacted after this one.
-}
pushLater : Item -> Int -> Float -> Pass -> Pass
pushLater item index moveTo pass =
    let
        target =
            moveTo + size pass.axis item
    in
    case pass.pendingLanes of
        Just lanes ->
            let
                ( hits, stamped ) =
                    LaneIndex.collisionsAfter index item pass.sorted lanes
            in
            List.foldl (pushIfHit item target) { pass | pendingLanes = Just stamped } hits

        Nothing ->
            pushFrom (index + 1) item target pass


pushFrom : Int -> Item -> Float -> Pass -> Pass
pushFrom index item target pass =
    case Array.get index pass.sorted of
        Just other ->
            if other.isStatic || pass.hasStatics || not (other.y > item.y + item.h) then
                pushFrom (index + 1) item target (pushIfHit item target index pass)

            else
                pass

        Nothing ->
            pass


pushIfHit : Item -> Float -> Int -> Pass -> Pass
pushIfHit item target index pass =
    case Array.get index pass.sorted of
        Just other ->
            if not other.isStatic && collides item other then
                push index other target pass

            else
                pass

        Nothing ->
            pass


push : Int -> Item -> Float -> Pass -> Pass
push index item moveTo pass =
    let
        probe =
            setPos pass.axis (pos pass.axis item + 1) item

        pushedLater =
            { pass
                | pendingLanes = Maybe.map (LaneIndex.remove pass.sorted index) pass.pendingLanes
                , sorted = Array.set index probe pass.sorted
            }
                |> pushLater probe (indexOf item pass) moveTo

        sorted =
            Array.set index (setPos pass.axis moveTo item) pushedLater.sorted
    in
    { pushedLater
        | sorted = sorted
        , pendingLanes = Maybe.map (LaneIndex.add sorted index) pushedLater.pendingLanes
        , pushed = index :: pushedLater.pushed
    }


{-| Moves the item one unit at a time towards 0 until it collides.
-}
moveTowardOrigin : Axis -> Pass -> Item -> Item
moveTowardOrigin along pass item =
    let
        start =
            pos along item
    in
    if start > 0 && blockerOf item pass == Nothing then
        case pass.placedLanes of
            Just lanes ->
                setPos along (LaneIndex.stopPosition item pass.placed lanes) item

            Nothing ->
                setPos along
                    (start - Array.foldl (reachSteps item along start) (toFloat (ceiling start)) pass.placed)
                    item

    else
        item


reachSteps : Item -> Axis -> Float -> Item -> Float -> Float
reachSteps item along start other steps =
    if
        (other.i == item.i)
            || (cross along item + crossSize along item <= cross along other)
            || (cross along item >= cross along other + crossSize along other)
    then
        steps

    else
        let
            distance =
                max 1 (toFloat (floor (start - end along other)) + 1)

            position =
                start - distance
        in
        if distance >= steps || position + size along item <= pos along other || position >= end along other then
            steps

        else
            distance


{-| Wraps an item that no longer fits its row to a later one.
-}
wrapOverflow : Pass -> Item -> Item
wrapOverflow pass item =
    if item.x + item.w > pass.cols then
        let
            next =
                { item | x = pass.cols - item.w, y = item.y + 1 }

            ( below, blocker ) =
                case blockerOf next pass of
                    Just hit ->
                        let
                            rawStop =
                                pushRow pass next

                            stop =
                                if rawStop + 1 > rawStop then
                                    rawStop

                                else
                                    infinity
                        in
                        skipRows pass stop next hit

                    Nothing ->
                        ( next, Nothing )

            wrapped =
                case blocker of
                    Just hit ->
                        if below.y == item.y then
                            { below | y = max below.y (rowPast hit below.y) }

                        else
                            below

                    Nothing ->
                        below
        in
        moveTowardOrigin Across pass wrapped

    else
        item


{-| Goes on to the row behind each blocker that leaves no room beside it, but not past `stop`.
-}
skipRows : Pass -> Float -> Item -> Item -> ( Item, Maybe Item )
skipRows pass stop item hit =
    let
        next =
            min stop (rowPast hit item.y)
    in
    if item.y < stop && hit.x + hit.w + item.w > pass.cols && next > item.y then
        let
            lower =
                { item | y = next }
        in
        case blockerOf lower pass of
            Just nextHit ->
                skipRows pass stop lower nextHit

            Nothing ->
                ( lower, Nothing )

    else
        ( item, Just hit )


{-| The last row the item can go to before it pushes a later one.
-}
pushRow : Pass -> Item -> Float
pushRow pass item =
    let
        stop =
            pushRowFrom (indexOf item pass + 1) pass item infinity -infinity
    in
    if stop == infinity then
        stop

    else if not (stop > item.y) then
        item.y

    else
        rowsLater (max 0 (toFloat (floor (stop - item.y)) - 1)) item.y


pushRowFrom : Int -> Pass -> Item -> Float -> Float -> Float
pushRowFrom index pass item stop barrier =
    case Array.get index pass.sorted of
        Just other ->
            if other.isStatic then
                pushRowFrom (index + 1) pass item stop barrier

            else
                let
                    left =
                        item.x + 1

                    from =
                        max other.y barrier - item.h

                    isInWay =
                        not (other.i == item.i || other.x >= left + item.w || other.x + other.w <= left)

                    nextStop =
                        if isInWay && other.y + other.h > max from item.y then
                            min stop from

                        else
                            stop

                    nextBarrier =
                        if pass.hasStatics then
                            barrier

                        else
                            max barrier other.y
                in
                pushRowFrom (index + 1) pass item nextStop nextBarrier

        Nothing ->
            stop


rowPast : Item -> Float -> Float
rowPast blocker y =
    let
        stop =
            blocker.y + blocker.h

        next =
            rowsLater (fewestSteps stop y (max 1 (toFloat (ceiling (stop - y))))) y
    in
    if next > y then
        next

    else
        stop


fewestSteps : Float -> Float -> Float -> Float
fewestSteps stop y steps =
    if steps > 1 && steps - 1 < steps && rowsLater (steps - 1) y >= stop then
        fewestSteps stop y (steps - 1)

    else
        steps
