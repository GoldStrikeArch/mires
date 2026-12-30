module Zindex exposing (Direction(..), moveByOne, moveToEnd)

{-| element/zindex.ts: moves the selected elements through the z-order.
-}

import Array exposing (Array)
import Element exposing (Element)
import Order
import Random exposing (Random)
import Scene
import Selection
import Set exposing (Set)


{-| `Left` is towards the back.
-}
type Direction
    = Left
    | Right


{-| Neighboring positions, both ends included.
-}
type alias Run =
    { first : Int, last : Int }


moveByOne : Direction -> Set String -> Array Element -> Random (Array Element)
moveByOne direction ids elements =
    let
        positions =
            positionsToMove ids elements

        runs =
            contiguousRuns positions

        ordered =
            if direction == Right then
                List.reverse runs

            else
                runs
    in
    List.foldl (moveRun direction) elements ordered
        |> Order.syncMoved (Selection.idsOf (at elements positions))


moveToEnd : Direction -> Set String -> Array Element -> Random (Array Element)
moveToEnd direction ids elements =
    let
        selected =
            Selection.idsOf (Selection.elements ids (Array.toList elements))

        positions =
            positionsToMove selected elements

        targets =
            at elements positions

        count =
            Array.length elements

        ( start, end ) =
            if direction == Left then
                ( 0, Maybe.withDefault -1 (List.maximum positions) + 1 )

            else
                ( Maybe.withDefault 0 (List.head positions), count )

        displaced =
            List.range start (end - 1)
                |> List.filter (\position -> not (List.member position positions))
                |> at elements

        middle =
            if direction == Left then
                targets ++ displaced

            else
                displaced ++ targets
    in
    concat [ Array.slice 0 start elements, Array.fromList middle, Array.slice end count elements ]
        |> Order.syncMoved (Selection.idsOf targets)


at : Array Element -> List Int -> List Element
at elements =
    List.filterMap (\position -> Array.get position elements)


concat : List (Array a) -> Array a
concat =
    List.foldl (\next all -> Array.append all next) Array.empty


moveRun : Direction -> Run -> Array Element -> Array Element
moveRun direction { first, last } elements =
    let
        boundary =
            if direction == Left then
                first

            else
                last

        slice start end =
            Array.slice start end elements

        moving =
            slice first (last + 1)

        count =
            Array.length elements
    in
    case targetPosition direction boundary elements of
        Just target ->
            if target == boundary then
                elements

            else if direction == Left then
                concat [ slice 0 target, moving, slice target first, slice (last + 1) count ]

            else
                concat [ slice 0 first, slice (last + 1) (target + 1), moving, slice (target + 1) count ]

        Nothing ->
            elements


{-| The positions of the elements to move, and of deleted elements between two of them.
-}
positionsToMove : Set String -> Array Element -> List Int
positionsToMove ids elements =
    let
        visit element { position, positions, deleted, deletedFrom } =
            if Set.member element.id ids then
                { position = position + 1
                , positions = position :: deleted ++ positions
                , deleted = []
                , deletedFrom = position + 1
                }

            else if element.isDeleted && deletedFrom == position then
                { position = position + 1
                , positions = positions
                , deleted = position :: deleted
                , deletedFrom = position + 1
                }

            else
                { position = position + 1, positions = positions, deleted = [], deletedFrom = deletedFrom }
    in
    Array.foldl visit { position = 0, positions = [], deleted = [], deletedFrom = -1 } elements
        |> .positions
        |> List.reverse


contiguousRuns : List Int -> List Run
contiguousRuns positions =
    let
        visit position runs =
            case runs of
                run :: others ->
                    if run.last == position - 1 then
                        { run | last = position } :: others

                    else
                        { first = position, last = position } :: runs

                [] ->
                    [ { first = position, last = position } ]
    in
    List.reverse (List.foldl visit [] positions)


{-| The position that a run moves to: past the next visible element, or past its whole group.
-}
targetPosition : Direction -> Int -> Array Element -> Maybe Int
targetPosition direction boundary elements =
    let
        ( start, step ) =
            if direction == Left then
                ( max 0 (boundary - 1), -1 )

            else
                ( boundary + 1, 1 )

        search position =
            case Array.get position elements of
                Just element ->
                    if element.isDeleted then
                        search (position + step)

                    else
                        Just ( position, element )

                Nothing ->
                    Nothing
    in
    case search start of
        Just ( position, element ) ->
            case List.reverse element.groupIds of
                groupId :: _ ->
                    let
                        siblings =
                            Selection.elementsInGroup groupId (Array.toList elements)

                        sibling =
                            if direction == Left then
                                List.head siblings

                            else
                                List.head (List.reverse siblings)
                    in
                    Maybe.andThen (\{ id } -> Scene.positionOf id elements) sibling

                [] ->
                    Just position

        Nothing ->
            Nothing
