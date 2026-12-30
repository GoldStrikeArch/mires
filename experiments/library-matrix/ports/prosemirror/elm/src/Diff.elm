module Diff exposing (diffEnd, diffStart)

{-| Where two fragments start and end to differ.
-}

import Fragment
import Model exposing (Body(..), Fragment, Node)
import Text


{-| The first position where two fragments that start at `pos` differ.
-}
diffStart : Int -> Fragment -> Fragment -> Maybe Int
diffStart pos a b =
    startOfDifference pos (Fragment.children a) (Fragment.children b)


startOfDifference : Int -> List Node -> List Node -> Maybe Int
startOfDifference pos nodesA nodesB =
    case ( nodesA, nodesB ) of
        ( [], [] ) ->
            Nothing

        ( a :: restA, b :: restB ) ->
            if a == b then
                startOfDifference (pos + Fragment.nodeSize a) restA restB

            else if not (Fragment.sameMarkup a b) then
                Just pos

            else
                case ( a.body, b.body ) of
                    ( Text textA, Text textB ) ->
                        Just (pos + Text.commonPrefix textA textB)

                    _ ->
                        case diffStart (pos + 1) (Model.content a) (Model.content b) of
                            Nothing ->
                                startOfDifference (pos + Fragment.nodeSize a) restA restB

                            found ->
                                found

        _ ->
            Just pos


{-| The last position where two fragments that end at the given positions differ, in each of them.
-}
diffEnd : ( Int, Int ) -> Fragment -> Fragment -> Maybe ( Int, Int )
diffEnd ends a b =
    endOfDifference ends (List.reverse (Fragment.children a)) (List.reverse (Fragment.children b))


endOfDifference : ( Int, Int ) -> List Node -> List Node -> Maybe ( Int, Int )
endOfDifference ( endA, endB ) nodesA nodesB =
    case ( nodesA, nodesB ) of
        ( [], [] ) ->
            Nothing

        ( a :: restA, b :: restB ) ->
            let
                size =
                    Fragment.nodeSize a
            in
            if a == b then
                endOfDifference ( endA - size, endB - size ) restA restB

            else if not (Fragment.sameMarkup a b) then
                Just ( endA, endB )

            else
                case ( a.body, b.body ) of
                    ( Text textA, Text textB ) ->
                        let
                            same =
                                Text.commonSuffix textA textB
                        in
                        Just ( endA - same, endB - same )

                    _ ->
                        case diffEnd ( endA - 1, endB - 1 ) (Model.content a) (Model.content b) of
                            Nothing ->
                                endOfDifference ( endA - size, endB - size ) restA restB

                            found ->
                                found

        _ ->
            Just ( endA, endB )
