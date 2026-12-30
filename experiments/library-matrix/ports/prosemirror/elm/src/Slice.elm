module Slice exposing (closed, empty, insertAt, maxOpen, removeBetween, size, toString)

{-| Pieces of documents that are open at the sides.
-}

import Error exposing (Error(..))
import Fragment
import Model exposing (Fragment, Node, Schema, Slice)
import Node


empty : Slice
empty =
    closed Fragment.empty


{-| A slice without open nodes.
-}
closed : Fragment -> Slice
closed content =
    { content = content, openStart = 0, openEnd = 0 }


{-| A slice of a fragment that is as open as possible on both sides.
-}
maxOpen : Fragment -> Slice
maxOpen content =
    { content = content
    , openStart = depthAlong Fragment.firstChild content
    , openEnd = depthAlong Fragment.lastChild content
    }


depthAlong : (Fragment -> Maybe Node) -> Fragment -> Int
depthAlong side content =
    case side content of
        Just node ->
            if Model.isLeaf node.type_ then
                0

            else
                1 + depthAlong side (Model.content node)

        Nothing ->
            0


{-| The number of positions that a slice adds to a document.
-}
size : Slice -> Int
size slice =
    slice.content.size - slice.openStart - slice.openEnd


toString : Slice -> String
toString slice =
    Fragment.toString slice.content
        ++ "("
        ++ String.fromInt slice.openStart
        ++ ","
        ++ String.fromInt slice.openEnd
        ++ ")"


{-| Inserts a fragment, unless it does not fit there.
-}
insertAt : Schema -> Int -> Fragment -> Slice -> Result Error (Maybe Slice)
insertAt schema pos fragment slice =
    insertInto schema fragment (pos + slice.openStart) (slice.openStart + 1) (slice.openEnd + 1) Nothing slice.content
        |> Result.map (Maybe.map (\content -> { slice | content = content }))


insertInto : Schema -> Fragment -> Int -> Int -> Int -> Maybe Node -> Fragment -> Result Error (Maybe Fragment)
insertInto schema fragment distance openStart openEnd parent content =
    let
        insertHere index =
            if openStart <= 0 && openEnd <= 0 && not (accepts index) then
                Nothing

            else
                Just
                    (Fragment.append
                        (Fragment.append (Fragment.cut 0 distance content) fragment)
                        (Fragment.cut distance content.size content)
                    )

        accepts index =
            Maybe.withDefault True (Maybe.map (Node.canReplace schema index index fragment) parent)
    in
    Fragment.findIndex distance content
        |> Result.andThen
            (\{ index, offset } ->
                case Fragment.child index content of
                    Just child ->
                        if offset == distance || Model.isText child then
                            Ok (insertHere index)

                        else
                            insertInto schema
                                fragment
                                (distance - offset - 1)
                                (if index == 0 then
                                    openStart - 1

                                 else
                                    0
                                )
                                (if index == Fragment.childCount content - 1 then
                                    openEnd - 1

                                 else
                                    0
                                )
                                (Just child)
                                (Model.content child)
                                |> Result.map
                                    (Maybe.map (\inner -> Fragment.replaceChild index (Node.copy inner child) content))

                    Nothing ->
                        Ok (insertHere index)
            )


{-| Removes a flat range.
-}
removeBetween : Int -> Int -> Slice -> Result Error Slice
removeBetween from to slice =
    removeRange (from + slice.openStart) (to + slice.openStart) slice.content
        |> Result.map (\content -> { slice | content = content })


removeRange : Int -> Int -> Fragment -> Result Error Fragment
removeRange from to content =
    let
        notFlat =
            Err (RangeError "Removing non-flat range")

        isInsideNode end =
            end.offset /= to && not (Maybe.withDefault True (Maybe.map Model.isText (Fragment.child end.index content)))

        removeHere end =
            if isInsideNode end then
                notFlat

            else
                Ok (Fragment.append (Fragment.cut 0 from content) (Fragment.cut to content.size content))
    in
    Result.map2 Tuple.pair (Fragment.findIndex from content) (Fragment.findIndex to content)
        |> Result.andThen
            (\( start, end ) ->
                case Fragment.child start.index content of
                    Just child ->
                        if start.offset == from || Model.isText child then
                            removeHere end

                        else if start.index /= end.index then
                            notFlat

                        else
                            removeRange (from - start.offset - 1) (to - start.offset - 1) (Model.content child)
                                |> Result.map (\inner -> Fragment.replaceChild start.index (Node.copy inner child) content)

                    Nothing ->
                        removeHere end
            )
