module Replace exposing (replace)

{-| The replacement of a range of a document by a slice.
-}

import Array exposing (Array)
import Error exposing (Error(..))
import Fragment
import Model exposing (Fragment, Node, Schema, Slice)
import Node
import NodeType
import ResolvedPos exposing (ResolvedPos)


{-| Nodes that are open on both sides of an edge are joined.
-}
replace : Schema -> Int -> Int -> Slice -> Node -> Result Error Node
replace schema from to slice doc =
    Result.map2 Tuple.pair (ResolvedPos.resolve doc from) (ResolvedPos.resolve doc to)
        |> Result.andThen
            (\( start, end ) ->
                if slice.openStart > ResolvedPos.depth start then
                    Err (ReplaceError "Inserted content deeper than insertion position")

                else if ResolvedPos.depth start - slice.openStart /= ResolvedPos.depth end - slice.openEnd then
                    Err (ReplaceError "Inconsistent open depths")

                else
                    replaceOuter schema start end slice 0
            )


replaceOuter : Schema -> ResolvedPos -> ResolvedPos -> Slice -> Int -> Result Error Node
replaceOuter schema from to slice depth =
    let
        index =
            ResolvedPos.index depth from

        node =
            ResolvedPos.node depth from

        content =
            Model.content node

        isAt pos =
            ResolvedPos.depth pos == depth
    in
    if index == ResolvedPos.index depth to && depth < ResolvedPos.depth from - slice.openStart then
        replaceOuter schema from to slice (depth + 1)
            |> Result.map (\inner -> Node.copy (Fragment.replaceChild index inner content) node)

    else if slice.content.size == 0 then
        replaceTwoWay schema from to depth
            |> Result.andThen (close schema node)

    else if slice.openStart == 0 && slice.openEnd == 0 && isAt from && isAt to then
        Fragment.append
            (Fragment.append (Fragment.cut 0 from.parentOffset content) slice.content)
            (Fragment.cut to.parentOffset content.size content)
            |> close schema node

    else
        prepareSlice slice from
            |> Result.andThen (\( start, end ) -> replaceThreeWay schema from start end to depth)
            |> Result.andThen (close schema node)


close : Schema -> Node -> Fragment -> Result Error Node
close schema node content =
    if NodeType.validContent schema content node.type_ then
        Ok (Node.copy content node)

    else
        Err (ReplaceError ("Invalid content for node " ++ node.type_.name))


checkJoin : Node -> Node -> Result Error ()
checkJoin main sub =
    if NodeType.compatibleContent sub.type_ main.type_ then
        Ok ()

    else
        Err (ReplaceError ("Cannot join " ++ sub.type_.name ++ " onto " ++ main.type_.name))


{-| The node at a depth before the join, when the one after it can be joined to it.
-}
joinable : ResolvedPos -> ResolvedPos -> Int -> Result Error Node
joinable before after depth =
    let
        node =
            ResolvedPos.node depth before
    in
    Result.map (\_ -> node) (checkJoin node (ResolvedPos.node depth after))


{-| `joinable` for the level below, if the outer position has one.
-}
joinableBelow : ResolvedPos -> ResolvedPos -> ResolvedPos -> Int -> Result Error (Maybe Node)
joinableBelow outer before after depth =
    if ResolvedPos.depth outer > depth then
        Result.map Just (joinable before after (depth + 1))

    else
        Ok Nothing


{-| The functions below add the new children of a node.
-}
addChildren : Int -> Int -> Node -> Array Node -> Array Node
addChildren from to node target =
    if from >= to then
        target

    else
        case Fragment.child from (Model.content node) of
            Just child ->
                addChildren (from + 1) to node (Fragment.push child target)

            Nothing ->
                target


addMaybe : Maybe Node -> Array Node -> Array Node
addMaybe node target =
    Maybe.withDefault target (Maybe.map (\added -> Fragment.push added target) node)


{-| Where the children after a position start, and the target with the rest of the text node that it is
in.
-}
startAfter : ResolvedPos -> Int -> Array Node -> ( Int, Array Node )
startAfter pos depth target =
    let
        index =
            ResolvedPos.index depth pos
    in
    if ResolvedPos.depth pos > depth then
        ( index + 1, target )

    else if ResolvedPos.textOffset pos > 0 then
        ( index + 1, addMaybe (ResolvedPos.nodeAfter pos) target )

    else
        ( index, target )


{-| Adds the start of the text node that a position is in.
-}
addTextBefore : ResolvedPos -> Int -> Array Node -> Array Node
addTextBefore pos depth target =
    if ResolvedPos.depth pos == depth && ResolvedPos.textOffset pos > 0 then
        addMaybe (ResolvedPos.nodeBefore pos) target

    else
        target


addBefore : ResolvedPos -> Int -> Array Node -> Array Node
addBefore pos depth target =
    addChildren 0 (ResolvedPos.index depth pos) (ResolvedPos.node depth pos) target
        |> addTextBefore pos depth


addAfter : ResolvedPos -> Int -> Array Node -> Array Node
addAfter pos depth target =
    let
        ( start, withText ) =
            startAfter pos depth target

        node =
            ResolvedPos.node depth pos
    in
    addChildren start (Fragment.childCount (Model.content node)) node withText


addBetween : ResolvedPos -> ResolvedPos -> Int -> Array Node -> Array Node
addBetween from to depth target =
    let
        ( start, withText ) =
            startAfter from depth target
    in
    addChildren start (ResolvedPos.index depth to) (ResolvedPos.node depth to) withText
        |> addTextBefore to depth


{-| Adds the join of the nodes at the level below.
-}
addTwoWay : Schema -> Maybe Node -> ResolvedPos -> ResolvedPos -> Int -> Array Node -> Result Error (Array Node)
addTwoWay schema open from to depth target =
    case open of
        Just node ->
            replaceTwoWay schema from to (depth + 1)
                |> Result.andThen (close schema node)
                |> Result.map (\joined -> Fragment.push joined target)

        Nothing ->
            Ok target


replaceTwoWay : Schema -> ResolvedPos -> ResolvedPos -> Int -> Result Error Fragment
replaceTwoWay schema from to depth =
    joinableBelow from from to depth
        |> Result.andThen (\open -> addTwoWay schema open from to depth (addBefore from depth Array.empty))
        |> Result.map (addAfter to depth >> Fragment.fromJoined)


replaceThreeWay : Schema -> ResolvedPos -> ResolvedPos -> ResolvedPos -> ResolvedPos -> Int -> Result Error Fragment
replaceThreeWay schema from start end to depth =
    let
        joinSides ( openStart, openEnd ) =
            case ( openStart, openEnd, ResolvedPos.index depth start == ResolvedPos.index depth end ) of
                ( Just before, Just after, True ) ->
                    checkJoin before after
                        |> Result.andThen (\_ -> replaceThreeWay schema from start end to (depth + 1))
                        |> Result.andThen (close schema before)
                        |> Result.map (\joined -> Fragment.push joined beforeFrom)

                _ ->
                    addTwoWay schema openStart from start depth beforeFrom
                        |> Result.map (addBetween start end depth)
                        |> Result.andThen (addTwoWay schema openEnd end to depth)

        beforeFrom =
            addBefore from depth Array.empty
    in
    Result.map2 Tuple.pair
        (joinableBelow from from start depth)
        (joinableBelow to end to depth)
        |> Result.andThen joinSides
        |> Result.map (addAfter to depth >> Fragment.fromJoined)


{-| Wraps the slice in the ancestors it goes into, and returns its ends, which then resolve to the same
depths.
-}
prepareSlice : Slice -> ResolvedPos -> Result Error ( ResolvedPos, ResolvedPos )
prepareSlice slice along =
    let
        extra =
            ResolvedPos.depth along - slice.openStart

        wrap depth content =
            let
                node =
                    Node.copy content (ResolvedPos.node depth along)
            in
            if depth == 0 then
                node

            else
                wrap (depth - 1) (Fragment.singleton node)

        root =
            wrap extra slice.content
    in
    Result.map2 Tuple.pair
        (ResolvedPos.resolve root (slice.openStart + extra))
        (ResolvedPos.resolve root ((Model.content root).size - slice.openEnd - extra))
