module ReplaceRange exposing (deleteRange, replaceRange, replaceRangeWith)

{-| Replacements that do what a user expects, which can cover more than the given range.
-}

import Array exposing (Array)
import Arrays
import ContentMatch
import Error exposing (Error)
import Fitter
import Fragment
import Model exposing (Fragment, Node, NodeType, Schema, Slice)
import Node
import ResolvedPos exposing (ResolvedPos)
import Slice
import Step
import Structure
import Transform exposing (Transform)


{-| What of the ancestor at a depth is replaced: all of it, or the part from before it up to the end of the
range.
-}
type Target
    = Covering Int
    | FromBefore Int


depthOf : Target -> Int
depthOf target =
    case target of
        Covering depth ->
            depth

        FromBefore depth ->
            depth


{-| The targets to try for a range, and the one to start with.
-}
findTargets : ResolvedPos -> ResolvedPos -> ( Target, Array Target )
findTargets start end =
    let
        outside =
            FromBefore (ResolvedPos.depth start + 1)

        -- The document itself cannot be replaced.
        covered =
            Array.map Covering (Array.filter (\depth -> depth > 0) (coveredDepths start end))

        isBoundary type_ =
            type_.spec.definingAsContext || type_.spec.isolating

        -- Prefers a covered depth that is not outside of a defining node, and adds the depths that `start` is
        -- at the start of behind the first target.
        search depth pos preferred targets =
            if depth == 0 || isBoundary (ResolvedPos.node depth start).type_ then
                ( preferred, targets )

            else if Arrays.member (Covering depth) targets then
                search (depth - 1) (pos - 1) (Covering depth) targets

            else if ResolvedPos.beforeNode depth start == pos then
                search (depth - 1)
                    (pos - 1)
                    preferred
                    (Array.append (Array.fromList [ outside, FromBefore depth ]) (Array.slice 1 (Array.length targets) targets))

            else
                search (depth - 1) (pos - 1) preferred targets
    in
    search (ResolvedPos.depth start) (start.pos - 1) outside (Array.append (Array.fromList [ outside ]) covered)


replaceRange : Int -> Int -> Slice -> Transform -> Result Error Transform
replaceRange from to slice tr =
    if Slice.size slice == 0 then
        deleteRange from to tr

    else
        Result.map2 Tuple.pair (ResolvedPos.resolve tr.doc from) (ResolvedPos.resolve tr.doc to)
            |> Result.andThen
                (\( start, end ) ->
                    if Fitter.fitsTrivially tr.schema start end slice then
                        Transform.step (Step.replaceStep from to slice) tr

                    else
                        replaceTarget start end slice tr
                )


{-| Tries each depth of the slice at each target, starting with the preferred ones.
-}
replaceTarget : ResolvedPos -> ResolvedPos -> Slice -> Transform -> Result Error Transform
replaceTarget start end slice tr =
    let
        ( preferred, targets ) =
            findTargets start end

        leftNodes =
            nodesAlongStart slice.openStart slice.content Array.empty
        preferredDepth =
            findPreferredDepth (ResolvedPos.node (depthOf preferred - 1) start) slice.openStart leftNodes

        preferredIndex =
            Maybe.withDefault 0 (Arrays.findIndex ((==) preferred) targets)

        targetAt index =
            Array.get (modBy (Array.length targets) (index + preferredIndex)) targets

        searchTargets index insert =
            if index == Array.length targets then
                Nothing

            else
                case targetAt index of
                    Just target ->
                        if fitsTarget tr.schema start insert target then
                            Just target

                        else
                            searchTargets (index + 1) insert

                    Nothing ->
                        Nothing

        searchDepths depth =
            let
                openDepth =
                    modBy (slice.openStart + 1) (depth + preferredDepth + 1)
            in
            if depth < 0 then
                Nothing

            else
                case Maybe.andThen (searchTargets 0) (Array.get openDepth leftNodes) of
                    Just target ->
                        Just ( openDepth, target )

                    Nothing ->
                        searchDepths (depth - 1)
    in
    case searchDepths slice.openStart of
        Just ( openDepth, target ) ->
            Transform.replace (ResolvedPos.beforeNode (depthOf target) start)
                (case target of
                    Covering depth ->
                        ResolvedPos.afterNode depth end

                    FromBefore _ ->
                        end.pos
                )
                { slice
                    | content = closeFragment tr.schema 0 slice.openStart openDepth Nothing slice.content
                    , openStart = openDepth
                }
                tr

        Nothing ->
            replaceAnyway start end slice start.pos end.pos targets (Array.length targets - 1) tr


{-| Adds the first nodes at each depth of a fragment, up to the given one.
-}
nodesAlongStart : Int -> Fragment -> Array Node -> Array Node
nodesAlongStart depth content nodes =
    case Fragment.firstChild content of
        Just node ->
            if depth == 0 then
                Array.push node nodes

            else
                nodesAlongStart (depth - 1) (Model.content node) (Array.push node nodes)

        Nothing ->
            nodes


{-| Covers the defining textblocks directly above the open depth, possibly past a textblock that is not
defining.
-}
findPreferredDepth : Node -> Int -> Array Node -> Int
findPreferredDepth around openStart leftNodes =
    let
        search depth preferred =
            case Array.get depth leftNodes of
                Just node ->
                    if definesContent node.type_ && not (Fragment.sameMarkup node around) then
                        search (depth - 1) depth

                    else if definesContent node.type_ || not (Model.isTextblock node.type_) then
                        preferred

                    else
                        search (depth - 1) preferred

                Nothing ->
                    preferred
    in
    search (openStart - 1) openStart


definesContent : NodeType -> Bool
definesContent type_ =
    type_.spec.definingForContent


fitsTarget : Schema -> ResolvedPos -> Node -> Target -> Bool
fitsTarget schema start insert target =
    let
        depth =
            depthOf target - 1

        index =
            ResolvedPos.index depth start
    in
    Node.canReplaceWith schema index index insert.type_ insert.marks (ResolvedPos.node depth start)
{-| Replaces the range, and then larger and larger ones as long as nothing fits.
-}
replaceAnyway : ResolvedPos -> ResolvedPos -> Slice -> Int -> Int -> Array Target -> Int -> Transform -> Result Error Transform
replaceAnyway start end slice from to targets index tr =
    case Array.get index targets of
        Nothing ->
            Ok tr

        Just target ->
            Transform.replace from to slice tr
                |> Result.andThen
                    (\replaced ->
                        if Transform.stepCount replaced > Transform.stepCount tr then
                            Ok replaced

                        else
                            case target of
                                Covering depth ->
                                    replaceAnyway start
                                        end
                                        slice
                                        (ResolvedPos.beforeNode depth start)
                                        (ResolvedPos.afterNode depth end)
                                        targets
                                        (index - 1)
                                        tr

                                FromBefore _ ->
                                    replaceAnyway start end slice from to targets (index - 1) tr
                    )


closeFragment : Schema -> Int -> Int -> Int -> Maybe Node -> Fragment -> Fragment
closeFragment schema depth oldOpen newOpen parent fragment =
    let
        closed =
            case Fragment.firstChild fragment of
                Just first ->
                    if depth < oldOpen then
                        Fragment.replaceChild 0
                            (Node.copy (closeFragment schema (depth + 1) oldOpen newOpen (Just first) (Model.content first)) first)
                            fragment

                    else
                        fragment

                Nothing ->
                    fragment

        fill match =
            let
                withStart =
                    append (ContentMatch.fillBefore schema { toEnd = False, start = 0 } closed match) (Just closed)
            in
            ContentMatch.matchFragment schema 0 (Fragment.childCount withStart) withStart match
                |> Maybe.andThen (ContentMatch.fillBefore schema { toEnd = True, start = 0 } Fragment.empty)
                |> append (Just withStart)

        append before after =
            Fragment.append (Maybe.withDefault Fragment.empty before) (Maybe.withDefault Fragment.empty after)
    in
    if depth > newOpen then
        Maybe.withDefault closed (Maybe.map (.type_ >> .contentMatch >> fill) parent)

    else
        closed


{-| Replaces a range by a node, which goes next to its parent when `from` is at the edge of it.
-}
replaceRangeWith : Int -> Int -> Node -> Transform -> Result Error Transform
replaceRangeWith from to node tr =
    let
        replaceAt start end =
            replaceRange start end (Slice.closed (Fragment.singleton node)) tr
    in
    if Model.isInline node.type_ || from /= to then
        replaceAt from to

    else
        ResolvedPos.resolve tr.doc from
            |> Result.andThen
                (\at ->
                    if (Model.content (ResolvedPos.parent at)).size > 0 then
                        Structure.insertPoint tr.schema tr.doc from node.type_

                    else
                        Ok Nothing
                )
            |> Result.map (Maybe.withDefault from)
            |> Result.andThen (\point -> replaceAt point point)


{-| Deletes a range, and the nodes around it that it covers.
-}
deleteRange : Int -> Int -> Transform -> Result Error Transform
deleteRange from to tr =
    Result.map2 Tuple.pair (ResolvedPos.resolve tr.doc from) (ResolvedPos.resolve tr.doc to)
        |> Result.andThen
            (\( start, end ) ->
                if startsTwoTextblocks start end then
                    Result.map2 Tuple.pair
                        (ResolvedPos.resolve tr.doc (moveBeforeStart start))
                        (ResolvedPos.resolve tr.doc (moveBeforeStart end))

                else
                    Ok ( start, end )
            )
        |> Result.andThen
            (\( start, end ) ->
                case findCovered tr.schema start end (coveredDepths start end) 0 of
                    Just ( coveredFrom, coveredTo ) ->
                        Transform.delete coveredFrom coveredTo tr

                    Nothing ->
                        Transform.delete (startOfOpenParent tr.schema start end 1) end.pos tr
            )


{-| Whether a range goes from the start of one textblock to the start of another, without isolating nodes
around only one of them.
-}
startsTwoTextblocks : ResolvedPos -> ResolvedPos -> Bool
startsTwoTextblocks start end =
    let
        isAtStart pos =
            Model.isTextblock (ResolvedPos.parent pos).type_ && pos.parentOffset == 0

        shared =
            ResolvedPos.sharedDepth end.pos start

        isIsolated pos =
            List.range (shared + 1) (ResolvedPos.depth pos)
                |> List.any (\depth -> (ResolvedPos.node depth pos).type_.spec.isolating)
    in
    isAtStart start
        && isAtStart end
        && (ResolvedPos.start (ResolvedPos.depth start) start /= ResolvedPos.start (ResolvedPos.depth end) end)
        && not (isIsolated start || isIsolated end)


{-| The position before the outermost node that a position is at the start of.
-}
moveBeforeStart : ResolvedPos -> Int
moveBeforeStart at =
    let
        leave depth pos =
            if depth > 0 && pos == ResolvedPos.start depth at then
                leave (depth - 1) (ResolvedPos.beforeNode depth at)

            else
                pos
    in
    leave (ResolvedPos.depth at) at.pos


{-| The range to delete for the first covered depth that can be emptied or removed.
-}
findCovered : Schema -> ResolvedPos -> ResolvedPos -> Array Int -> Int -> Maybe ( Int, Int )
findCovered schema start end depths position =
    case Array.get position depths of
        Nothing ->
            Nothing

        Just depth ->
            let
                isLast =
                    position == Array.length depths - 1
                canRemove =
                    isLast
                        || Node.canReplace schema
                            (ResolvedPos.index (depth - 1) start)
                            (ResolvedPos.indexAfter (depth - 1) end)
                            Fragment.empty
                            (ResolvedPos.node (depth - 1) start)
            in
            if (isLast && depth == 0) || (ResolvedPos.node depth start).type_.contentMatch.validEnd then
                Just ( ResolvedPos.start depth start, ResolvedPos.end depth end )

            else if depth > 0 && canRemove then
                Just ( ResolvedPos.beforeNode depth start, ResolvedPos.afterNode depth end )

            else
                findCovered schema start end depths (position + 1)
{-| Where to delete from when no depth is covered: before the outermost node that the range covers the start
of and leaves at its end, if that can be removed.
-}
startOfOpenParent : Schema -> ResolvedPos -> ResolvedPos -> Int -> Int
startOfOpenParent schema start end depth =
    let
        ( startDepth, endDepth ) =
            ( ResolvedPos.depth start, ResolvedPos.depth end )
    in
    if depth > min startDepth endDepth then
        start.pos

    else if
        (start.pos - ResolvedPos.start depth start == startDepth - depth)
            && (end.pos > ResolvedPos.end depth start)
            && (ResolvedPos.end depth end - end.pos /= endDepth - depth)
            && (ResolvedPos.start (depth - 1) start == ResolvedPos.start (depth - 1) end)
            && Node.canReplace schema
                (ResolvedPos.index (depth - 1) start)
                (ResolvedPos.index (depth - 1) end)
                Fragment.empty
                (ResolvedPos.node (depth - 1) start)
    then
        ResolvedPos.beforeNode depth start

    else
        startOfOpenParent schema start end (depth + 1)


{-| The depths at which a range covers the whole content of the nodes, the deepest first.
-}
coveredDepths : ResolvedPos -> ResolvedPos -> Array Int
coveredDepths from to =
    let
        ( fromDepth, toDepth ) =
            ( ResolvedPos.depth from, ResolvedPos.depth to )

        isIsolating depth pos =
            (ResolvedPos.node depth pos).type_.spec.isolating

        isInTextblock pos =
            (ResolvedPos.parent pos).type_.inlineContent

        search depth covered =
            let
                start =
                    ResolvedPos.start depth from

                isOutside =
                    (start < from.pos - (fromDepth - depth))
                        || (ResolvedPos.end depth to > to.pos + (toDepth - depth))

                joinsTextblocks =
                    (depth == fromDepth && depth == toDepth && depth > 0)
                        && isInTextblock from
                        && isInTextblock to
                        && (ResolvedPos.start (depth - 1) to == start - 1)
            in
            if depth < 0 || isOutside || isIsolating depth from || isIsolating depth to then
                covered
            else if start == ResolvedPos.start depth to || joinsTextblocks then
                search (depth - 1) (Array.push depth covered)

            else
                search (depth - 1) covered
    in
    search (min fromDepth toDepth) Array.empty
